"""Record of tickets this app created: who they belong to and which draft made them.

Jira's search index can lag a few seconds behind a new ticket. This record means a ticket the user
just created still shows up in a status check, and a retried draft is never created twice.
Kept in Postgres when it is configured, otherwise in a SQLite file.
"""

from __future__ import annotations

from pathlib import Path

from app.core.sql import Sql


class TicketStore:
    def __init__(self, where: Path | Sql) -> None:
        self._sql = where if isinstance(where, Sql) else Sql(path=Path(where))
        self._sql.execute(
            "CREATE TABLE IF NOT EXISTS tickets "
            "(ticket_key TEXT PRIMARY KEY, email TEXT NOT NULL, request_id TEXT UNIQUE, "
            "n BIGINT NOT NULL DEFAULT 0)"
        )
        try:  # a SQLite file from an earlier version has no order column
            self._sql.execute("ALTER TABLE tickets ADD COLUMN n INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass

    def record(self, key: str, email: str, request_id: str) -> None:
        self._sql.execute(
            "DELETE FROM tickets WHERE request_id = ? AND ticket_key <> ?", (request_id, key)
        )
        self._sql.execute(
            "INSERT INTO tickets (ticket_key, email, request_id, n) "
            "VALUES (?, ?, ?, (SELECT COALESCE(MAX(n), 0) + 1 FROM tickets)) "
            "ON CONFLICT (ticket_key) DO UPDATE SET email = excluded.email, "
            "request_id = excluded.request_id, n = excluded.n",
            (key, email.casefold(), request_id),
        )

    def keys_for(self, email: str) -> list[str]:
        rows = self._sql.all(
            "SELECT ticket_key FROM tickets WHERE email = ? ORDER BY n DESC, ticket_key DESC",
            (email.casefold(),),
        )
        return [row[0] for row in rows]

    def key_for_request(self, request_id: str) -> str | None:
        row = self._sql.one("SELECT ticket_key FROM tickets WHERE request_id = ?", (request_id,))
        return row[0] if row else None
