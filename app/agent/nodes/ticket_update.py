"""Add information to an existing ticket, or change its priority.

Only a ticket found under the employee's own email can be chosen, and nothing is written until the
employee confirms. Interrupting nodes run again from the top when the user replies, so nothing
before `interrupt` may have side effects.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from langgraph.types import Command, interrupt

from app.agent.drafting import make_update
from app.agent.parsing import choose_ticket, is_no, is_retry, is_yes
from app.agent.state import AgentState, Deps, heard, say
from app.tickets.port import TicketError, is_open

log = logging.getLogger(__name__)

UNAVAILABLE = "I couldn't reach the ticket system just now. Please try again later."
NOTHING_CHANGED = "Okay, I haven't changed anything."


def _stop(update: dict, text: str) -> Command:
    update["outbox"] = [text]
    update.setdefault("history", []).append(("assistant", text))
    return Command(update=update, goto="__end__")


def _chosen(ticket: dict) -> dict:
    return {"target": {"key": ticket["key"], "summary": ticket["summary"], "url": ticket["url"]}}


def find_for_update(state: AgentState, deps: Deps) -> Command:
    email = state["email"]
    try:
        found = [t for t in deps.tickets.find_by_email(email) if is_open(t)]
    except TicketError as error:
        log.error("ticket search failed: %s", error)
        return Command(update=say(UNAVAILABLE, route="ticket_update"), goto="__end__")
    if not found:
        text = f"I couldn't find an open ticket for {email}. Would you like me to create one?"
        return Command(update=say(text, route="ticket_update", issue=""), goto="offer")

    wanted = state.get("wanted_key", "")
    match = next((t for t in found if t.key == wanted), None)
    if match or (not wanted and len(found) == 1):
        ticket = asdict(match or found[0])
        return Command(
            update={**_chosen(ticket), "wanted_key": "", "route": "ticket_update"},
            goto="ask_change",
        )
    note = f"I couldn't find an open ticket {wanted} under {email}. " if wanted else ""
    listed = [asdict(t) | {"comments": []} for t in found]
    lines = [f"{n}. {t.key}: {t.summary} ({t.status})" for n, t in enumerate(found, 1)]
    text = f"{note}Your open tickets:\n" + "\n".join(lines)
    return Command(
        update=say(text, route="ticket_update", tickets=listed, wanted_key=""),
        goto="select_for_update",
    )


def select_for_update(state: AgentState) -> Command:
    prompt = "Which one would you like to update? Reply with its number or ticket ID."
    reply = interrupt({"kind": "select", "prompt": prompt})
    update = heard(prompt, reply)
    if chosen := choose_ticket(reply, state["tickets"]):
        return Command(update={**update, **_chosen(chosen), "tickets": []}, goto="ask_change")
    if is_no(reply):
        return _stop(update, NOTHING_CHANGED)
    return Command(update=update, goto="route")


def ask_change(state: AgentState, deps: Deps) -> Command:
    key, summary = state["target"]["key"], state["target"]["summary"]
    prompt = (
        f"What would you like to add or change on {key} ({summary})? You can give more details, "
        'or say for example "change priority to High".'
    )
    reply = interrupt({"kind": "change", "prompt": prompt})
    update = heard(prompt, reply)
    if is_no(reply):
        return _stop(update, NOTHING_CHANGED)
    change = make_update(deps.llm, reply)
    return Command(
        update={**update, "change": change, "update_failed": False}, goto="confirm_update"
    )


def confirm_update(state: AgentState, deps: Deps) -> Command:
    change, key = state["change"], state["target"]["key"]
    lines = [f"  Ticket: {key}: {state['target']['summary']}"]
    if change["comment"]:
        lines.append(f"  Add comment: {change['comment']}")
    if change["priority"]:
        lines.append(f"  New priority: {change['priority']}")
    question = (
        'Say "try again" to retry, tell me what to change, or "no" to cancel.'
        if state.get("update_failed")
        else 'Shall I apply this update? Reply "yes", tell me what to change, or "no" to cancel.'
    )
    prompt = "\n".join(lines) + f"\n\n{question}"
    reply = interrupt({"kind": "confirm_update", "prompt": prompt})
    update = heard(prompt, reply)
    if is_yes(reply) or (state.get("update_failed") and is_retry(reply)):
        return Command(update=update, goto="apply_update")
    if is_no(reply):
        return _stop({**update, "update_failed": False}, NOTHING_CHANGED)
    revised = make_update(deps.llm, reply)
    merged = {
        "comment": revised["comment"] or change["comment"],
        "priority": revised["priority"] or change["priority"],
    }
    return Command(update={**update, "change": merged}, goto="confirm_update")


def apply_update(state: AgentState, deps: Deps) -> Command:
    change, target = state["change"], state["target"]
    try:
        if change["priority"]:
            deps.tickets.set_priority(target["key"], change["priority"])
        if change["comment"]:
            deps.tickets.add_comment(
                target["key"], f"Update from {state['email']}: {change['comment']}"
            )
    except TicketError as error:
        log.error("ticket update failed: %s", error)
        text = (
            f"I couldn't update {target['key']} just now. Your update is saved; you can try again."
        )
        return Command(
            update=say(text, update_failed=True, route="ticket_update_failed"),
            goto="confirm_update",
        )
    text = f"Done. {target['key']} has been updated: {target['url']}"
    update = say(text, change={}, target={}, update_failed=False, route="ticket_updated")
    return Command(update=update, goto="anything_else")
