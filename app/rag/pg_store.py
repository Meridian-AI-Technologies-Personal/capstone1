"""Postgres with pgvector: the shared version of the vector index and the embedding cache.

`PgVectorStore` has the same methods as ChromaStore (rebuild, count, ids, query), and the same
safeguards: cosine similarity, and the embedding model and vector size are recorded when the index
is built and checked when it is opened. Search is exact (no approximate index), which is fast at
this size and returns the true nearest chunks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager

import psycopg
import psycopg_pool

from app.core.sql import Sql
from app.rag.checks import check_domain, check_k
from app.rag.models import Chunk
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError, VectorStoreUnavailable

TABLE = "kb_chunks"
META = "kb_index"

_COLUMNS = (
    "chunk_id, doc_id, title, domain, topic, kind, section_path, text_display, text_embed, "
    "token_count, origin"
)


@contextmanager
def _reachable():
    """Turn a lost or unreachable database into VectorStoreUnavailable."""
    try:
        yield
    except (psycopg.OperationalError, psycopg.InterfaceError, psycopg_pool.PoolTimeout) as error:
        raise VectorStoreUnavailable(f"Postgres is unavailable ({type(error).__name__})") from error


def _literal(vector: Sequence[float]) -> str:
    """A vector in pgvector's text form, so no special database adapter is needed."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def _to_chunk(row: tuple) -> Chunk:
    return Chunk(
        chunk_id=row[0],
        doc_id=row[1],
        title=row[2],
        domain=row[3],
        topic=row[4],
        kind=row[5],
        section_path=row[6],
        text_display=row[7],
        text_embed=row[8],
        token_count=int(row[9]),
        origin=row[10],
    )


class PgVectorStore:
    def __init__(self, sql: Sql, embedding_model: str = "text-embedding-3-small") -> None:
        if sql.kind != "postgres":
            raise ValueError("PgVectorStore needs Postgres")
        self._sql, self._model = sql, embedding_model
        self._dimension: int | None = None

    # -- build --------------------------------------------------------------------------------

    def rebuild(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Replace the whole index. Returns the vector dimension. Search is unavailable for the
        second or two while the table is recreated, so rebuild when nobody is asking questions."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            raise ValueError("nothing to index")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("vectors have different lengths")

        self._sql.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._sql.execute(f"DROP TABLE IF EXISTS {TABLE}")
        self._sql.execute(
            f"CREATE TABLE {TABLE} (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, title TEXT, "
            "domain TEXT, topic TEXT, kind TEXT, section_path TEXT, text_display TEXT, "
            f"text_embed TEXT, token_count INTEGER, origin TEXT, embedding vector({dimension}) NOT NULL)"
        )
        self._sql.execute(f"CREATE INDEX ON {TABLE} (domain)")
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.title,
                c.domain,
                c.topic,
                c.kind,
                c.section_path,
                c.text_display,
                c.text_embed,
                c.token_count,
                c.origin,
                _literal(v),
            )
            for c, v in zip(chunks, vectors)
        ]
        self._sql.many(
            f"INSERT INTO {TABLE} ({_COLUMNS}, embedding) VALUES (?,?,?,?,?,?,?,?,?,?,?,?::vector)",
            rows,
        )
        self._sql.execute(
            f"CREATE TABLE IF NOT EXISTS {META} "
            "(id INTEGER PRIMARY KEY, embedding_model TEXT NOT NULL, dimension INTEGER NOT NULL)"
        )
        self._sql.execute(f"DELETE FROM {META}")
        self._sql.execute(f"INSERT INTO {META} VALUES (1, ?, ?)", (self._model, dimension))
        self._dimension = dimension
        return dimension

    # -- query --------------------------------------------------------------------------------

    def is_built(self) -> bool:
        """False if there is no index. Raises VectorStoreUnavailable if the database cannot be reached."""
        try:
            self._open()
            return True
        except IndexNotBuiltError:
            return False

    def count(self) -> int:
        self._open()
        with _reachable():
            return int(self._sql.one(f"SELECT COUNT(*) FROM {TABLE}")[0])

    def ids(self) -> frozenset[str]:
        self._open()
        with _reachable():
            return frozenset(row[0] for row in self._sql.all(f"SELECT chunk_id FROM {TABLE}"))

    def query(
        self, vector: Sequence[float], k: int = 5, domain: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks to `vector`, best first, as (chunk, cosine similarity)."""
        check_k(k)
        check_domain(domain)
        expected = self._open()
        if len(vector) != expected:
            raise IndexMismatchError(
                f"query vector has {len(vector)} dimensions but the index has {expected}. "
                "Rebuild the index with the current embedding model."
            )
        literal = _literal(vector)
        where, params = ("WHERE domain = ?", (literal, domain)) if domain else ("", (literal,))
        with _reachable():
            rows = self._sql.all(
                f"SELECT {_COLUMNS}, 1 - (embedding <=> ?::vector) AS similarity FROM {TABLE} "
                f"{where} ORDER BY embedding <=> ?::vector LIMIT {int(k)}",
                (params[0], *params[1:], literal),
            )
        return [(_to_chunk(row), float(row[11])) for row in rows]

    # -- internals ----------------------------------------------------------------------------

    def _open(self) -> int:
        """Check the index exists and was built with this embedding model; return its dimension."""
        if self._dimension is None:
            try:
                with _reachable():
                    row = self._sql.one(f"SELECT embedding_model, dimension FROM {META}")
            except psycopg.errors.UndefinedTable as error:  # the index was never built
                raise IndexNotBuiltError(
                    "there is no vector index in Postgres. Build it with: python -m scripts.build_kb"
                ) from error
            if row is None:
                raise IndexNotBuiltError(
                    "there is no vector index in Postgres. Build it with: python -m scripts.build_kb"
                )
            if row[0] != self._model:
                raise IndexMismatchError(
                    f"the index was built with {row[0]!r} but this run uses {self._model!r}. "
                    "Rebuild the index: python -m scripts.build_kb"
                )
            self._dimension = int(row[1])
        return self._dimension


class SqlEmbeddingCache:
    """The embedding cache in the shared database: sha256(model + text) -> JSON list of floats."""

    def __init__(self, sql: Sql) -> None:
        self._sql = sql
        sql.execute(
            "CREATE TABLE IF NOT EXISTS embedding_cache (key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
        )

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        keys = list(keys)
        for start in range(0, len(keys), 500):
            part = keys[start : start + 500]
            marks = ",".join("?" * len(part))
            for key, vector in self._sql.all(
                f"SELECT key, vector FROM embedding_cache WHERE key IN ({marks})", tuple(part)
            ):
                found[key] = json.loads(vector)
        return found

    def put_many(self, items: dict[str, list[float]]) -> None:
        self._sql.many(
            "INSERT INTO embedding_cache (key, vector) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET vector = excluded.vector",
            [(key, json.dumps(vector)) for key, vector in items.items()],
        )

    def __len__(self) -> int:
        return int(self._sql.one("SELECT COUNT(*) FROM embedding_cache")[0])
