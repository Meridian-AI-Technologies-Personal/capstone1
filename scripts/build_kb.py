"""Build the search indexes from kb/raw.

  * BM25 keyword index  : saved as .bm25/bm25.json. Needs no key and no network.
  * Dense vector index  : embeds every chunk with OpenAI and stores it in ChromaDB, and also in
                          Postgres (pgvector) when DATABASE_URL is set.

Usage:  python -m scripts.build_kb        (from the project root)
        python scripts/build_kb.py

The BM25 index is built first, so it is available even if the OpenAI step fails. Embeddings are
cached on disk: later rebuilds only pay for texts that changed, and fully cached rebuilds need no
OPENAI_API_KEY at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.rag.embedder import EmbeddingError  # noqa: E402
from app.rag.ingest import build_bm25_index, build_dense_index, load_documents  # noqa: E402
from app.rag.pg_store import PgVectorStore, SqlEmbeddingCache  # noqa: E402
from app.rag.retriever import bm25_file, make_chroma_store, make_embedder, postgres_sql  # noqa: E402


def seed_postgres_cache(settings, sql) -> int:
    """Copy embeddings already paid for on this machine into Postgres, so they are not bought again."""
    from app.rag.embedder import EmbeddingCache

    cache = SqlEmbeddingCache(sql)
    local = EmbeddingCache(settings.embedding_cache_path)
    copied, batch = 0, {}
    for key, vector in local.items():
        batch[key] = vector
        if len(batch) == 100:
            cache.put_many(batch)
            copied, batch = copied + len(batch), {}
    cache.put_many(batch)
    return copied + len(batch)


def main() -> int:
    settings = get_settings()
    docs = load_documents()
    print(f"Read {len(docs)} files from kb/raw")

    bm25_chunks = build_bm25_index(docs, bm25_file(settings))
    print(f"BM25 index      : {bm25_chunks} chunks -> {bm25_file(settings)}")

    print(f"Embedding model : {settings.embedding_model}")
    print(f"Vector index    : {settings.chroma_path}")
    sql = postgres_sql(settings)
    try:
        if sql:
            print(
                f"Postgres        : copied {seed_postgres_cache(settings, sql)} cached embeddings"
            )
            pg_report = build_dense_index(
                docs, make_embedder(settings), PgVectorStore(sql, settings.embedding_model)
            )
            print(
                f"Postgres index  : {pg_report.chunks} chunks (vector size {pg_report.dimension})"
            )
        report = build_dense_index(docs, make_embedder(settings), make_chroma_store(settings))
    except EmbeddingError as error:
        print(f"\nERROR (vector index): {error}")
        print("The BM25 index was built and works without a key.")
        return 2

    print("\n" + "=" * 56)
    print(f"  Files read                 : {report.documents}")
    print(f"  Chunks in BM25 index       : {bm25_chunks}")
    print(f"  Chunks in vector index     : {report.chunks}   (vector size {report.dimension})")
    print(f"  Vectors served from cache  : {report.cache_hits}   (free)")
    print(f"  Texts sent to OpenAI       : {report.api_texts}   in {report.api_calls} request(s)")
    print(f"  Time (vector step)         : {report.seconds:.1f} s")
    print("=" * 56)
    if bm25_chunks != report.chunks:
        print("WARNING: the two indexes have different chunk counts. Rebuild both.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
