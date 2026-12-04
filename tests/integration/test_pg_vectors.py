"""The pgvector store and the Postgres embedding cache, against a real Postgres.

Runs only when TEST_DATABASE_URL is set, and works in a scratch schema that is dropped afterwards.
The server must allow the `vector` extension.
"""

import os
import uuid

import pytest

from app.core import sql as sql_module
from app.core.sql import Sql
from app.rag.chunking import chunk_documents
from app.rag.embedder import OpenAIEmbedder
from app.rag.ingest import load_documents
from app.rag.pg_store import PgVectorStore, SqlEmbeddingCache
from app.rag.vector_store import ChromaStore, IndexMismatchError, IndexNotBuiltError
from smartdesk_fakes import HashingEmbedder

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to run"
)

EMBEDDER = HashingEmbedder()


@pytest.fixture()
def db():
    import psycopg
    from psycopg.conninfo import make_conninfo

    # A temporary database of its own, so a test can never see or change the real tables.
    url = os.environ["TEST_DATABASE_URL"]
    name = "test_" + uuid.uuid4().hex[:10]
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    scratch = make_conninfo(url, dbname=name)
    try:
        with psycopg.connect(scratch, autocommit=True) as scratch_db:
            scratch_db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        pool = sql_module.postgres_pool(scratch)
        yield Sql(pool=pool)
        pool.close()
    finally:
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


@pytest.fixture()
def chunks():
    return chunk_documents(load_documents())


def test_it_finds_the_same_chunks_as_the_local_index(db, chunks, tmp_path):
    vectors = EMBEDDER.embed_documents([c.text_embed for c in chunks])
    pg = PgVectorStore(db, EMBEDDER.model_name)
    local = ChromaStore(tmp_path, collection="cmp", embedding_model=EMBEDDER.model_name)
    assert pg.rebuild(chunks, vectors) == HashingEmbedder.DIM == local.rebuild(chunks, vectors)
    assert pg.count() == len(chunks) and pg.ids() == local.ids()

    for query in ("how do I reset my password", "sick leave days per year", "vpn will not connect"):
        vector = EMBEDDER.embed_query(query)
        theirs = [(c.chunk_id, round(s, 4)) for c, s in pg.query(vector, k=5)]
        # Search here is exact, so it must equal a brute-force ranking (the local index is
        # approximate and may order near-ties differently).
        exact = sorted(
            (
                (c.chunk_id, round(sum(a * b for a, b in zip(vector, v)), 4))
                for c, v in zip(chunks, vectors)
            ),
            key=lambda t: -t[1],
        )[:5]
        assert [s for _, s in theirs] == [s for _, s in exact]
        assert set(i for i, _ in theirs[:2]) == set(i for i, _ in exact[:2])
        assert 1 >= theirs[0][1] >= theirs[-1][1]  # best first
        assert theirs[0][0] in {c.chunk_id for c, _ in local.query(vector, k=5)}


def test_domain_filter_round_trip_and_rebuilds_replace_everything(db, chunks):
    vectors = EMBEDDER.embed_documents([c.text_embed for c in chunks])
    store = PgVectorStore(db, EMBEDDER.model_name)
    store.rebuild(chunks, vectors)
    hits = store.query(EMBEDDER.embed_query("leave"), k=5, domain="HR")
    assert hits and all(c.domain == "HR" for c, _ in hits)
    chunk = hits[0][0]
    original = next(c for c in chunks if c.chunk_id == chunk.chunk_id)
    assert chunk == original  # every field survives the round trip
    store.rebuild(chunks[:3], vectors[:3])
    assert store.count() == 3


def test_not_built_and_wrong_model_are_clear_errors(db, chunks):
    store = PgVectorStore(db, EMBEDDER.model_name)
    assert not store.is_built()
    with pytest.raises(IndexNotBuiltError):
        store.count()
    store.rebuild(chunks[:3], EMBEDDER.embed_documents([c.text_embed for c in chunks[:3]]))
    with pytest.raises(IndexMismatchError):
        PgVectorStore(db, "another-model").count()
    with pytest.raises(IndexMismatchError):
        store.query([0.1, 0.2], k=3)


def test_embedding_cache_survives_and_saves_api_calls(db):
    cache = SqlEmbeddingCache(db)
    assert len(cache) == 0
    cache.put_many({"a": [0.5, 1.0], "b": [2.0]})
    cache.put_many({"a": [9.0]})  # updating an entry works
    assert cache.get_many(["a", "b", "zzz"]) == {"a": [9.0], "b": [2.0]}

    class Counting:
        calls = 0

    class Sdk:
        def __init__(self):
            self.embeddings = self

        def create(self, model, input):
            Counting.calls += 1
            from types import SimpleNamespace

            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)
                ]
            )

    embedder = OpenAIEmbedder(client=Sdk(), cache=cache, model="m", wait=lambda *_: 0)
    first = embedder.embed_documents(["hello", "world!"])
    again = embedder.embed_documents(["hello", "world!"])
    assert first == again == [[5.0], [6.0]] and Counting.calls == 1
