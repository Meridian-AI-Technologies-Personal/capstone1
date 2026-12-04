"""Create the ticket. Reached only from the confirmation step."""

from __future__ import annotations

import logging

from langgraph.types import Command

from app.agent.drafting import find_duplicate
from app.agent.nodes.ticket_collect import refusal
from app.agent.state import AgentState, Deps, say
from app.tickets.port import TicketDraft, TicketError, is_open

log = logging.getLogger(__name__)


def _failed(**updates) -> Command:
    text = (
        "The ticket system is unavailable right now, so I couldn't create the ticket. "
        "Your details are saved; you can try again."
    )
    update = say(text, create_failed=True, route="ticket_create_failed", **updates)
    return Command(update=update, goto="confirm")


def create(state: AgentState, deps: Deps) -> Command:
    content = state["draft"]
    try:
        # Checked here too, as the draft may have been edited or the email changed since. A retry of
        # a failed attempt skips it: the ticket it would find may be its own.
        if not state.get("create_attempted"):
            found = deps.tickets.find_by_email(state["email"])
            existing = find_duplicate(deps.llm, content, [t for t in found if is_open(t)])
            if existing:
                return Command(update=refusal(existing, state["email"]), goto="duplicate")
    except TicketError as error:
        log.error("duplicate check failed: %s", error)
        return _failed()
    try:
        ticket = deps.tickets.create(TicketDraft(email=state["email"], **content))
    except TicketError as error:
        log.error("ticket creation failed: %s", error)
        return _failed(create_attempted=True)
    text = f"Done. Your ticket {ticket.key} has been created: {ticket.url}"
    update = say(text, draft={}, issue="", create_failed=False, route="ticket_created")
    return Command(update=update, goto="anything_else")
