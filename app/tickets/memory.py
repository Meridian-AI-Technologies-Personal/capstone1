"""Practice mode: tickets kept in memory. Nothing leaves this computer. Used by tests and the CLI."""

from __future__ import annotations

from dataclasses import replace

from app.tickets.port import Comment, Ticket, TicketDraft, TicketError


class InMemoryTickets:
    def __init__(self, prefix: str = "SD", start: int = 1, fail_creates: int = 0) -> None:
        self._prefix = prefix
        self._next = start
        self._tickets: dict[str, tuple[str, Ticket]] = {}  # key -> (email, ticket)
        self._by_request: dict[str, str] = {}
        self.fail_creates = (
            fail_creates  # make the next N create calls fail (to simulate an outage)
        )
        self.create_calls = 0
        self.fail_updates = 0  # make the next N updates fail (to simulate an outage)

    def seed(
        self,
        key: str,
        email: str,
        summary: str,
        status: str = "Open",
        comments: list[str] | None = None,
    ) -> None:
        ticket = Ticket(
            key,
            summary,
            status,
            f"https://practice.invalid/browse/{key}",
            comments=tuple(Comment("Support team", text) for text in comments or []),
        )
        self._tickets[key] = (email.casefold(), ticket)

    def create(self, draft: TicketDraft) -> Ticket:
        self.create_calls += 1
        if self.fail_creates > 0:
            self.fail_creates -= 1
            raise TicketError("the ticket system did not respond (simulated)")
        if draft.request_id in self._by_request:
            return self._tickets[self._by_request[draft.request_id]][1]
        while f"{self._prefix}-{self._next}" in self._tickets:
            self._next += 1
        key = f"{self._prefix}-{self._next}"
        self.seed(key, draft.email, draft.summary)
        self._by_request[draft.request_id] = key
        return self._tickets[key][1]

    def find_by_email(self, email: str) -> list[Ticket]:
        return [t for owner, t in self._tickets.values() if owner == email.casefold()]

    def _change(self, key: str, **changes) -> None:
        if self.fail_updates > 0:
            self.fail_updates -= 1
            raise TicketError("the ticket system did not respond (simulated)")
        ticket = self.get(key)
        self._tickets[key] = (self._tickets[key][0], replace(ticket, **changes))

    def add_comment(self, key: str, text: str) -> None:
        comments = self.get(key).comments
        if all(c.text != text for c in comments):
            self._change(key, comments=(*comments, Comment("SmartDesk AI", text)))

    def set_priority(self, key: str, priority: str) -> None:
        self._change(key, priority=priority)

    def get(self, key: str) -> Ticket:
        if key not in self._tickets:
            raise TicketError(f"no ticket {key}")
        return self._tickets[key][1]
