"""Where conversations are kept, so they survive a restart: Postgres if configured, else SQLite."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

log = logging.getLogger(__name__)


def open_checkpointer(path: Path, database_url: str = ""):
    if database_url:
        try:
            return _postgres_saver(database_url)
        except Exception as error:
            log.warning(
                "Postgres is unavailable, keeping conversations in SQLite (%s)",
                type(error).__name__,
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The web chat handles messages on worker threads; the saver serialises its own access.
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False, timeout=10))
    saver.setup()
    return saver


def _postgres_saver(url: str):
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    from app.core.sql import postgres_pool

    # The saver needs rows as dictionaries and no server-side prepared statements.
    pool = postgres_pool(url, prepare_threshold=0, row_factory=dict_row)
    saver = PostgresSaver(pool)
    saver.setup()
    return saver
