"""Load kb/raw, chunk, embed (OpenAI) and index into ChromaDB and BM25.

M1 (this milestone): read the knowledge-base files into `Document` objects.
Later milestones add embedding and indexing to this module.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.rag.bm25 import BM25Index
from app.rag.chunking import chunk_documents
from app.rag.embedder import Embedder
from app.rag.models import Document
from app.rag.vector_store import ChromaStore

DEFAULT_KB_ROOT = Path(__file__).resolve().parents[2] / "kb" / "raw"
REQUIRED_KEYS = {"id", "title", "domain", "topic", "source"}

# A file starts with "---", then the YAML, then a line with only "---", then the body.
# DOTALL lets "." match newlines. The "?" makes the YAML part stop at the FIRST closing "---".
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


def parse_document(path: Path) -> Document:
    """Read one Markdown file with YAML front matter and return a Document.

    Requirements (see tests/unit/test_ingest.py):
      * Accept both LF and CRLF line endings. The returned body must contain no "\\r".
      * The front matter sits between a leading "---" line and the next "---" line.
      * Raise ValueError, with the file path in the message, when the front matter is missing
        or lacks any key in REQUIRED_KEYS (name the missing keys).
      * `body` is everything after the front matter with leading and trailing whitespace stripped.
    """
    path = Path(path)
    # Git on Windows can turn "\n" into "\r\n". Normalise first so the regex always sees "\n".
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")

    match = _FRONT_MATTER.match(text)
    if match is None:
        raise ValueError(f"{path}: missing front matter (expected '---' ... '---' at the top)")

    front_matter, body = match.groups()
    try:
        meta = yaml.safe_load(front_matter) or {}
    except yaml.YAMLError as error:
        # Re-raise as ValueError so callers handle one error type, and name the file.
        raise ValueError(f"{path}: front matter is not valid YAML ({error})") from error
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: front matter must be key: value pairs")

    missing = REQUIRED_KEYS - set(meta)
    if missing:
        raise ValueError(f"{path}: front matter is missing keys {sorted(missing)}")

    return Document(
        doc_id=str(meta["id"]),
        title=str(meta["title"]),
        domain=str(meta["domain"]),
        topic=str(meta["topic"]),
        source=str(meta["source"]),
        body=body.strip(),
        path=str(path),
    )


def load_documents(root: Path = DEFAULT_KB_ROOT) -> list[Document]:
    """Load every *.md file under `root`, in a deterministic (sorted by path) order.

    Requirements:
      * Ignore files that are not Markdown (for example .gitkeep).
      * Raise ValueError mentioning "duplicate" if two files share a doc_id.
    """
    documents: list[Document] = []
    seen: dict[str, str] = {}  # doc_id -> the file that first used it

    # rglob("*.md") already skips .gitkeep and .txt files. sorted() makes the order stable.
    for path in sorted(Path(root).rglob("*.md")):
        document = parse_document(path)
        if document.doc_id in seen:
            raise ValueError(
                f"duplicate doc_id {document.doc_id!r} in {path} (already used by {seen[document.doc_id]})"
            )
        seen[document.doc_id] = str(path)
        documents.append(document)
    return documents


# --------------------------------------------------------------------------------------------
# M3: build the dense index
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildReport:
    documents: int
    chunks: int
    dimension: int
    cache_hits: int  # unique texts served from the on-disk cache (free)
    api_texts: int  # unique texts sent to the embedding API (paid)
    api_calls: int
    seconds: float


def build_dense_index(docs: list[Document], embedder: Embedder, store: ChromaStore) -> BuildReport:
    """Chunk the documents, embed every chunk and replace the ChromaDB collection.

    Rebuilding is idempotent: the same documents always give the same chunk ids, and unchanged
    texts come from the embedding cache instead of the API.
    """
    started = time.perf_counter()
    chunks = chunk_documents(docs)
    vectors = embedder.embed_documents([chunk.text_embed for chunk in chunks])
    dimension = store.rebuild(chunks, vectors)
    stats = getattr(embedder, "stats", None)  # fakes in tests may not track statistics
    return BuildReport(
        documents=len(docs),
        chunks=len(chunks),
        dimension=dimension,
        cache_hits=getattr(stats, "cache_hits", 0),
        api_texts=getattr(stats, "api_texts", 0),
        api_calls=getattr(stats, "api_calls", 0),
        seconds=time.perf_counter() - started,
    )


def build_bm25_index(docs: list[Document], path: Path) -> int:
    """Chunk the documents and save a BM25 index to `path`. Returns the number of chunks.

    Uses the same deterministic chunking as build_dense_index, so both indexes describe exactly
    the same chunks (same ids), which hybrid fusion in the next milestone relies on.
    """
    chunks = chunk_documents(docs)
    BM25Index(chunks).save(path)
    return len(chunks)
