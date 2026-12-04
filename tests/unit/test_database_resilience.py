"""A dropped or unreachable Postgres must not break answers: retry, then fall back."""

from contextlib import contextmanager
from types import SimpleNamespace

import psycopg
import pytest

from app.core.sql import Sql
from app.rag.embedder import OpenAIEmbedder
from app.rag.hybrid import HybridRetriever
from app.rag.pg_store import PgVectorStore
from app.rag.vector_store import IndexNotBuiltError, VectorStoreUnavailable


class FlakyPool:
    """A connection pool whose first connections fail the way a closed idle connection does."""

    def __init__(self, failures, error=psycopg.OperationalError("server closed the connection")):
        self.failures, self.error, self.attempts = failures, error, 0

    @contextmanager
    def connection(self):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error
        yield SimpleNamespace(
            execute=lambda query, params=(): SimpleNamespace(fetchall=lambda: [(1,)]),
            cursor=lambda: _Cursor(),
        )


class _Cursor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, query, rows):
        pass


def test_a_dropped_connection_is_retried_once():
    pool = FlakyPool(failures=1)
    assert Sql(pool=pool).all("SELECT 1") == [(1,)]
    assert pool.attempts == 2


def test_a_second_failure_is_raised():
    pool = FlakyPool(failures=2)
    with pytest.raises(psycopg.OperationalError):
        Sql(pool=pool).all("SELECT 1")
    assert pool.attempts == 2  # no endless retrying


def test_other_errors_are_not_retried():
    pool = FlakyPool(failures=5, error=ValueError("bad query"))
    with pytest.raises(ValueError):
        Sql(pool=pool).execute("SELECT 1")
    assert pool.attempts == 1


def test_batch_writes_are_retried_too():
    pool = FlakyPool(failures=1)
    Sql(pool=pool).many("INSERT INTO t VALUES (?)", [(1,), (2,)])
    assert pool.attempts == 2


# ----------------------------------------------------------------------------- vector store


class DownSql:
    kind = "postgres"

    def __init__(self, error):
        self.error = error

    def one(self, *args):
        raise self.error

    all = execute = one


def store(error):
    return PgVectorStore(DownSql(error), "model")


def test_an_unreachable_database_is_not_reported_as_a_missing_index():
    with pytest.raises(VectorStoreUnavailable):
        store(psycopg.OperationalError("down")).is_built()
    with pytest.raises(VectorStoreUnavailable):
        store(psycopg.OperationalError("down")).query([0.1], k=3)


def test_a_missing_index_is_still_reported_as_one():
    with pytest.raises(IndexNotBuiltError):
        store(psycopg.errors.UndefinedTable("no table")).count()


# ------------------------------------------------------------------------------ search


class Hit(SimpleNamespace):
    pass


class Dense:
    def __init__(self, error):
        self.error = error

    def search(self, query, k=5, domain=None):
        raise self.error


class Keyword:
    def search(self, query, k=5, domain=None):
        from app.rag.models import Chunk, RetrievedChunk

        chunk = Chunk("c1", "IT-01", "Passwords", "IT", "t", "policy", "S", "text", "text", 3, "x")
        return [RetrievedChunk(chunk=chunk, bm25_score=3.0)]


def test_search_falls_back_to_keywords_when_the_vector_database_is_down():
    outcome = HybridRetriever(Dense(VectorStoreUnavailable("down")), Keyword()).search_detailed(
        "reset password", k=3
    )
    assert outcome.degraded and [h.chunk.chunk_id for h in outcome.chunks] == ["c1"]


def test_a_broken_index_still_fails_loudly():
    with pytest.raises(IndexNotBuiltError):
        HybridRetriever(Dense(IndexNotBuiltError("no index")), Keyword()).search_detailed("q", k=3)


# --------------------------------------------------------------------------- embedding cache


class BrokenCache:
    def get_many(self, keys):
        raise psycopg.OperationalError("down")

    put_many = get_many


def test_an_unreachable_embedding_cache_only_costs_an_api_call():
    calls = []

    class Sdk:
        def __init__(self):
            self.embeddings = self

        def create(self, model, input):
            calls.append(list(input))
            return SimpleNamespace(
                data=[SimpleNamespace(index=i, embedding=[1.0, 2.0]) for i, _ in enumerate(input)]
            )

    embedder = OpenAIEmbedder(client=Sdk(), cache=BrokenCache(), model="m", wait=lambda *_: 0)
    assert embedder.embed_documents(["a", "b"]) == [[1.0, 2.0], [1.0, 2.0]]
    assert len(calls) == 1
