"""What the agent needs from a ticketing system, independent of Jira."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

CATEGORIES = ("IT", "HR", "Onboarding", "Payroll", "Other")
PRIORITIES = ("Low", "Medium", "High", "Critical")
CLOSED_STATUSES = {"done", "closed", "resolved", "completed", "canceled", "cancelled", "declined"}


class TicketError(RuntimeError):
    """The ticketing system could not complete a request. Safe to log; never contains secrets."""


@dataclass(frozen=True)
class TicketDraft:
    email: str
    summary: str
    description: str
    category: str
    priority: str
    request_id: str  # same id for every retry of one draft, so a ticket is never created twice


@dataclass(frozen=True)
class Comment:
    author: str
    text: str
    created: str = ""


@dataclass(frozen=True)
class Ticket:
    key: str
    summary: str
    status: str
    url: str
    priority: str = ""
    created: str = ""
    comments: tuple[Comment, ...] = ()


def is_open(ticket: Ticket) -> bool:
    return ticket.status.casefold() not in CLOSED_STATUSES


class TicketPort(Protocol):
    def create(self, draft: TicketDraft) -> Ticket: ...

    def find_by_email(self, email: str) -> list[Ticket]:
        """Tickets for this employee, newest first. Comments may be empty; use `get` for details."""
        ...

    def get(self, key: str) -> Ticket: ...

    def add_comment(self, key: str, text: str) -> None:
        """Add a comment the employee can see. Repeating the same text does not add it twice."""
        ...

    def set_priority(self, key: str, priority: str) -> None: ...
