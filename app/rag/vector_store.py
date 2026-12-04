"""ChromaDB wrapper: store chunk vectors and search them.

Settings that silently break retrieval if forgotten, and are therefore set here once:
  * distance is COSINE (Chroma's default is L2);
  * `embedding_function=None`: we supply our own OpenAI vectors. Without this, Chroma would
    quietly download and use its own default model instead;
  * the embedding model name is stored in the collection and checked on open, because querying an
    index with a different model than built it gives plausible-looking but wrong results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.rag.checks import check_domain, check_k
from app.rag.models import Chunk

DEFAULT_COLLECTION = "smartdesk_kb"


class IndexNotBuiltError(RuntimeError):
    """The collection does not exist yet. Run: python -m scripts.build_kb"""


class VectorStoreUnavailable(RuntimeError):
    """The vector database could not be reached. Search can fall back to keyword search."""


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model or vector size than the query uses."""


def _to_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Chroma metadata may only hold str, int, float or bool. No lists, no None."""
    return {
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "domain": chunk.domain,
        "topic": chunk.topic,
        "kind": chunk.kind,
        "section_path": chunk.section_path,
        "text_embed": chunk.text_embed,
        "token_count": chunk.token_count,
        "origin": chunk.origin,
    }


def _to_chunk(chunk_id: str, document: str, metadata: dict) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=metadata["doc_id"],
        title=metadata["title"],
        domain=metadata["domain"],
        topic=metadata["topic"],
        kind=metadata["kind"],
        section_path=metadata["section_path"],
        text_display=document,  # the document column holds the clean display text
        text_embed=metadata["text_embed"],
        token_count=int(metadata["token_count"]),
        origin=metadata["origin"],
    )


class ChromaStore:
    def __init__(
        self,
        path: Path | str,
        collection: str = DEFAULT_COLLECTION,
        embedding_model: str = "text-embedding-3-small",
        batch_size: int | None = None,
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._name = collection
        self._model = embedding_model
        self._batch_size = batch_size
        self._collection = None

    # -- build --------------------------------------------------------------------------------

    def rebuild(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Replace the whole collection. Returns the vector dimension.

        Deleting first (instead of upserting into the old collection) means chunks that no
        longer exist in the knowledge base cannot linger and be retrieved.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            raise ValueError("nothing to index")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("vectors have different lengths")

        if self._name in self._existing_names():
            self._client.delete_collection(self._name)
        collection = self._client.create_collection(
            self._name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": self._model, "dimension": dimension},
        )
        step = self._batch_size or self._client.get_max_batch_size()
        for start in range(0, len(chunks), step):
            part = slice(start, start + step)
            collection.upsert(
                ids=[c.chunk_id for c in chunks[part]],
                embeddings=[list(v) for v in vectors[part]],
                documents=[c.text_display for c in chunks[part]],
                metadatas=[_to_metadata(c) for c in chunks[part]],
            )
        self._collection = collection
        return dimension

    # -- query --------------------------------------------------------------------------------

    def count(self) -> int:
        return self._open().count()

    def ids(self) -> frozenset[str]:
        """Every chunk id in the collection. Used to check it matches the BM25 index."""
        return frozenset(self._open().get(include=[])["ids"])

    def query(
        self, vector: Sequence[float], k: int = 5, domain: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks to `vector`, best first, as (chunk, cosine similarity).

        `domain` (for example "IT") restricts the search to chunks of that domain.
        """
        check_k(k)
        check_domain(domain)
        collection = self._open()
        expected = collection.metadata.get("dimension")
        if expected is not None and len(vector) != expected:
            raise IndexMismatchError(
                f"query vector has {len(vector)} dimensions but the index has {expected}. "
                "Rebuild the index with the current embedding model."
            )
        total = collection.count()
        if total == 0:
            return []
        result = collection.query(
            query_embeddings=[list(vector)],
            n_results=min(k, total),
            where={"domain": domain} if domain else None,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, document, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            # Chroma returns cosine DISTANCE (0 = identical). Convert to similarity.
            hits.append((_to_chunk(chunk_id, document, metadata), 1.0 - distance))
        return hits

    # -- internals ----------------------------------------------------------------------------

    def _existing_names(self) -> set[str]:
        return {c if isinstance(c, str) else c.name for c in self._client.list_collections()}

    def _open(self):
        if self._collection is None:
            if self._name not in self._existing_names():
                raise IndexNotBuiltError(
                    f"collection {self._name!r} does not exist. Build it with: python -m scripts.build_kb"
                )
            collection = self._client.get_collection(self._name, embedding_function=None)
            built_with = (collection.metadata or {}).get("embedding_model")
            if built_with != self._model:
                raise IndexMismatchError(
                    f"the index was built with {built_with!r} but this run uses {self._model!r}. "
                    "Rebuild the index: python -m scripts.build_kb"
                )
            self._collection = collection
        return self._collection
