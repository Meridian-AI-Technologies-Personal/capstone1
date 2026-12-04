"""Collect the problem and the email, then draft summary, description, category and priority."""

from __future__ import annotations

import logging
import uuid

from langgraph.types import Command, interrupt

from app.agent.drafting import find_duplicate, make_draft
from app.agent.parsing import find_email, is_no, is_yes, looks_like_bad_email
from app.agent.state import AgentState, Deps, heard, say
from app.tickets.port import Ticket, TicketError, is_open

log = logging.getLogger(__name__)

MAX_EMAIL_ATTEMPTS = 3


def _stop(update: dict, text: str) -> Command:
    update["outbox"] = [text]
    update.setdefault("history", []).append(("assistant", text))
    return Command(update=update, goto="__end__")


def ask_issue(state: AgentState) -> Command:
    """Make sure there is a problem to describe before asking for anything else."""
    if state.get("issue", "").strip():
        return Command(update={"after_email": "draft"}, goto="collect_email")
    prompt = "What problem should the ticket describe?"
    reply = interrupt({"kind": "issue", "prompt": prompt})
    update = heard(prompt, reply)
    if is_no(reply):
        return _stop(update, "Okay, no ticket was created.")
    if email := find_email(reply):
        update["email"] = email
    return Command(
        update={**update, "issue": reply.strip(), "after_email": "draft"}, goto="collect_email"
    )


def collect_email(state: AgentState) -> Command:
    goal = {"status": "fetch_tickets", "update": "find_for_update"}.get(
        state.get("after_email", ""), "draft"
    )
    if state.get("email"):
        return Command(goto=goal)
    attempts = state.get("email_attempts", 0)
    prompt = (
        "That doesn't look like a valid email address. Please type it like name@company.com."
        if attempts
        else "Please share your work email address."
    )
    reply = interrupt({"kind": "email", "prompt": prompt})
    update = heard(prompt, reply)
    if email := find_email(reply):
        return Command(update={**update, "email": email}, goto=goal)
    if is_no(reply):
        return _stop(update, "Okay, I've stopped there. Nothing was created.")
    if not looks_like_bad_email(reply) and len(reply.split()) > 3:
        return Command(update=update, goto="route")  # they moved on to something else
    if attempts + 1 >= MAX_EMAIL_ATTEMPTS:
        return _stop(
            update,
            "I couldn't read a valid email address, so I've stopped there. Nothing was created.",
        )
    return Command(update={**update, "email_attempts": attempts + 1}, goto="collect_email")


def draft(state: AgentState, deps: Deps) -> Command:
    content = make_draft(deps.llm, state["issue"], state.get("history", []))
    # The request id ties every retry of this draft to one ticket.
    content["request_id"] = uuid.uuid4().hex
    try:
        open_tickets = [t for t in deps.tickets.find_by_email(state["email"]) if is_open(t)]
    except TicketError as error:  # checked again before anything is created
        log.warning("duplicate check postponed: %s", error)
        open_tickets = []
    if existing := find_duplicate(deps.llm, content, open_tickets):
        return Command(
            update={**refusal(existing, state["email"]), "draft": content}, goto="duplicate"
        )
    update = say(
        "Here's the ticket summary:", draft=content, create_failed=False, create_attempted=False
    )
    return Command(update=update, goto="confirm")


def refusal(existing: Ticket, email: str) -> dict:
    """Say why no ticket will be created, and remember which one already covers it."""
    text = (
        f"I can't create this ticket: the same request from {email} already exists as "
        f"{existing.key}: {existing.summary} ({existing.status}).\n{existing.url}"
    )
    target = {"key": existing.key, "summary": existing.summary, "url": existing.url}
    return say(text, target=target, route="ticket_duplicate")


def duplicate(state: AgentState) -> Command:
    key = state["target"]["key"]
    prompt = f"Would you like to add details to {key} instead? (yes/no)"
    reply = interrupt({"kind": "duplicate", "prompt": prompt})
    update = heard(prompt, reply)
    if is_yes(reply):
        return Command(update={**update, "draft": {}, "issue": ""}, goto="ask_change")
    if is_no(reply):
        return _stop({**update, "draft": {}, "issue": ""}, "Okay, no new ticket was created.")
    return Command(update=update, goto="route")
