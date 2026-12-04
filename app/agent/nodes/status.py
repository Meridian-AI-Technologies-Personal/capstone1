"""Look up tickets by email, list them, let the user pick one, show status and comments."""

from __future__ import annotations

import logging
from dataclasses import asdict

from langgraph.types import Command, interrupt

from app.agent.parsing import choose_ticket, is_no
from app.agent.state import AgentState, Deps, heard, say
from app.tickets.port import Ticket, TicketError

log = logging.getLogger(__name__)

UNAVAILABLE = "I couldn't reach the ticket system just now. Please try again later."
MAX_COMMENTS = 3


def render_ticket(ticket: Ticket) -> str:
    lines = [f"{ticket.key}: {ticket.summary}", f"Status: {ticket.status}"]
    if ticket.priority:
        lines.append(f"Priority: {ticket.priority}")
    if ticket.comments:
        lines.append("Latest comments:")
        lines += [f"  - {c.author}: {c.text}" for c in ticket.comments[-MAX_COMMENTS:]]
    else:
        lines.append("No comments from the support team yet.")
    lines.append(ticket.url)
    return "\n".join(lines)


def _show(deps: Deps, key: str) -> tuple[dict, str]:
    """The reply about one ticket, and the node that comes next."""
    try:
        text = render_ticket(deps.tickets.get(key))
        return say(text, tickets=[], wanted_key=""), "anything_else"
    except TicketError as error:
        log.error("ticket %s could not be read: %s", key, error)
        return say(UNAVAILABLE), "__end__"


def fetch_tickets(state: AgentState, deps: Deps) -> Command:
    email = state["email"]
    try:
        found = deps.tickets.find_by_email(email)
    except TicketError as error:
        log.error("ticket search failed: %s", error)
        return Command(update=say(UNAVAILABLE, route="ticket_status"), goto="__end__")

    if not found:
        text = f"I couldn't find any tickets for {email}. Would you like me to create one?"
        return Command(update=say(text, route="ticket_status", issue=""), goto="offer")

    wanted = state.get("wanted_key", "")
    if wanted:  # only ever shown if it is one of this employee's own tickets
        match = next((t for t in found if t.key == wanted), None)
        if match:
            update, after = _show(deps, match.key)
            return Command(update={**update, "route": "ticket_status"}, goto=after)
        note = f"I couldn't find {wanted} under {email}. "
    else:
        note = ""
    if len(found) == 1:
        update, after = _show(deps, found[0].key)
        update["outbox"] = [note + update["outbox"][0]]
        return Command(update={**update, "route": "ticket_status"}, goto=after)

    listed = [asdict(t) | {"comments": []} for t in found]
    lines = [f"{n}. {t.key}: {t.summary} ({t.status})" for n, t in enumerate(found, 1)]
    text = f"{note}You have {len(found)} tickets:\n" + "\n".join(lines)
    return Command(update=say(text, route="ticket_status", tickets=listed), goto="select")


def select(state: AgentState, deps: Deps) -> Command:
    prompt = "Which one would you like details on? Reply with its number or ticket ID."
    reply = interrupt({"kind": "select", "prompt": prompt})
    update = heard(prompt, reply)
    chosen = choose_ticket(reply, state["tickets"])
    if chosen:
        shown, after = _show(deps, chosen["key"])
        shown["history"] = update["history"] + shown["history"]
        return Command(update={**update, **shown}, goto=after)
    if is_no(reply):
        text = "Okay. Anything else I can help with?"
        update["outbox"] = [text]
        update["history"].append(("assistant", text))
        return Command(update=update, goto="__end__")
    return Command(update=update, goto="route")
