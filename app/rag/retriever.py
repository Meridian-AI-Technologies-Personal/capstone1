"""Retrieval. M3 provides dense (vector) search; M4 to M6 add BM25, fusion and reranking.

Everything the agent will need is behind `search(query, k, domain) -> list[RetrievedChunk]`, so
the agent never depends on ChromaDB or OpenAI directly.
"""

from __future__ import annotations

import logging

from app.core.config import Settings, get_settings
from app.core.sql import shared_sql
from app.rag.bm25 import INDEX_FILENAME, BM25Index
from app.rag.checks import check_domain, check_k
from app.rag.embedder import Embedder, EmbeddingCache, OpenAIEmbedder
from app.rag.models import RetrievedChunk
from app.rag.pg_store import PgVectorStore, SqlEmbeddingCache
from app.rag.vector_store import ChromaStore, VectorStoreUnavailable

log = logging.getLogger(__name__)


class DenseRetriever:
    """Embed the query, then ask ChromaDB for the nearest chunks."""

    def __init__(self, store: ChromaStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def search(self, query: str, k: int = 5, domain: str | None = None) -> list[RetrievedChunk]:
        """Top `k` chunks for `query`, best first. `domain` ("IT", "HR", ...) filters the search."""
        if not query or not query.strip():
            raise ValueError("query is empty")
        check_k(k)  # validate BEFORE embedding, so a bad call never costs an API request
        check_domain(domain)
        vector = self._embedder.embed_query(query.strip())
        return [
            RetrievedChunk(chunk=chunk, dense_score=similarity)
            for chunk, similarity in self._store.query(vector, k=k, domain=domain)
        ]


class BM25Retriever:
    """Keyword search. Needs no API key and no network."""

    def __init__(self, index: BM25Index) -> None:
        self._index = index

    def search(self, query: str, k: int = 5, domain: str | None = None) -> list[RetrievedChunk]:
        """Top `k` chunks by BM25 score, best first. May return fewer than `k` (or none)."""
        if not query or not query.strip():
            raise ValueError("query is empty")
        return [
            RetrievedChunk(chunk=chunk, bm25_score=score)
            for chunk, score in self._index.search(query, k=k, domain=domain)
        ]


def postgres_sql(settings: Settings):
    """The shared Postgres connection, or None when it is not configured or not reachable."""
    url = settings.database_url.get_secret_value()
    if not url:
        return None
    sql = shared_sql(url, settings.sqlite_path)
    return sql if sql.kind == "postgres" else None


def make_embedder(settings: Settings) -> OpenAIEmbedder:
    """The real embedder, with its cache in Postgres if configured, else on disk."""
    sql = postgres_sql(settings)
    return OpenAIEmbedder(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        cache=SqlEmbeddingCache(sql) if sql else EmbeddingCache(settings.embedding_cache_path),
    )


def make_store(settings: Settings):
    """The vector index to search: Postgres if it is configured and built there, else ChromaDB."""
    if sql := postgres_sql(settings):
        store = PgVectorStore(sql, settings.embedding_model)
        try:
            if store.is_built():
                return store
            log.warning("no vector index in Postgres yet; using the local ChromaDB index")
        except VectorStoreUnavailable:
            log.warning("Postgres is unreachable; using the local ChromaDB index")
    return make_chroma_store(settings)


def make_chroma_store(settings: Settings) -> ChromaStore:
    return ChromaStore(
        settings.chroma_path,
        collection=settings.chroma_collection,
        embedding_model=settings.embedding_model,
    )


def open_dense_retriever(settings: Settings | None = None) -> DenseRetriever:
    """Open the index that `python -m scripts.build_kb` built. This is what the agent will call."""
    settings = settings or get_settings()
    return DenseRetriever(make_store(settings), make_embedder(settings))


def bm25_file(settings: Settings):
    return settings.bm25_path / INDEX_FILENAME


def open_bm25_retriever(settings: Settings | None = None) -> BM25Retriever:
    """Open the index that `python -m scripts.build_kb` saved."""
    settings = settings or get_settings()
    return BM25Retriever(BM25Index.load(bm25_file(settings)))
