"""One small database helper that works on Postgres (shared, hosted) or a SQLite file (local).

Queries are written once, with `?` placeholders and only SQL both databases understand.
`open_sql` uses Postgres when DATABASE_URL is set and reachable, and falls back to SQLite if not.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

log = logging.getLogger(__name__)


class Sql:
    """Either `path` (SQLite) or `pool` (a psycopg connection pool)."""

    def __init__(self, path: Path | None = None, pool: object | None = None) -> None:
        if (path is None) == (pool is None):
            raise ValueError("give a SQLite path or a Postgres pool, not both")
        self._pool = pool
        self._path = Path(path) if path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def kind(self) -> str:
        return "postgres" if self._pool is not None else "sqlite"

    def execute(self, query: str, params: tuple = ()) -> None:
        self._run(query, params, fetch=False)

    def all(self, query: str, params: tuple = ()) -> list[tuple]:
        return self._run(query, params, fetch=True)

    def many(self, query: str, rows: list[tuple]) -> None:
        """Run one statement for every row of parameters, in a single transaction."""
        if not rows:
            return
        if self._pool is not None:

            def run():
                with self._pool.connection() as connection, connection.cursor() as cursor:
                    cursor.executemany(query.replace("?", "%s"), rows)

            self._retry_once(run)
            return
        with closing(sqlite3.connect(self._path, timeout=10)) as db, db:
            db.executemany(query, rows)

    @staticmethod
    def _retry_once(run):
        """Azure closes idle connections. The pool discards a dead one, so a second try works."""
        import psycopg

        try:
            return run()
        except (psycopg.OperationalError, psycopg.InterfaceError) as error:
            log.warning(
                "a Postgres connection was dropped; retrying once (%s)", type(error).__name__
            )
            return run()

    def one(self, query: str, params: tuple = ()) -> tuple | None:
        rows = self.all(query, params)
        return rows[0] if rows else None

    def _run(self, query: str, params: tuple, fetch: bool):
        if self._pool is not None:

            def run():
                with self._pool.connection() as connection:  # commits on success
                    cursor = connection.execute(query.replace("?", "%s"), params)
                    return [tuple(row) for row in cursor.fetchall()] if fetch else None

            return self._retry_once(run)
        with closing(sqlite3.connect(self._path, timeout=10)) as db, db:
            cursor = db.execute(query, params)
            return cursor.fetchall() if fetch else None


def postgres_pool(url: str, **kwargs):
    """A connection pool, or an exception if the server cannot be reached within a few seconds."""
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=5,
        open=False,
        timeout=10,
        max_idle=240,  # servers and firewalls close idle connections; replace ours before that
        check=ConnectionPool.check_connection,  # test a connection before handing it out
        kwargs={"autocommit": True, "connect_timeout": 8, **kwargs},
    )
    pool.open()
    try:
        pool.wait(timeout=12)
    except Exception:
        pool.close()
        raise
    return pool


def open_sql(database_url: str, sqlite_path: Path) -> Sql:
    if database_url:
        try:
            return Sql(pool=postgres_pool(database_url))
        except Exception as error:
            log.warning(
                "Postgres is unavailable, using the local SQLite file (%s)", type(error).__name__
            )
    return Sql(path=sqlite_path)


_shared: dict[tuple, Sql] = {}
_shared_lock = threading.Lock()


def shared_sql(database_url: str, sqlite_path: Path) -> Sql:
    """One database helper (and connection pool) for the whole program, made on first use."""
    with _shared_lock:
        key = (database_url, str(sqlite_path))
        if key not in _shared:
            _shared[key] = open_sql(database_url, sqlite_path)
        return _shared[key]
