"""Offer ticket creation when the knowledge base cannot answer, or no ticket was found.

Interrupting nodes run again from the top when the user replies, so nothing before `interrupt`
may have side effects.
"""

from __future__ import annotations

from langgraph.types import Command, interrupt

from app.agent.parsing import (
    find_email,
    is_just_an_email,
    is_no,
    is_yes,
    looks_like_bad_email,
)
from app.agent.state import AgentState, heard


def offer(state: AgentState) -> Command:
    prompt = (
        'Reply "yes" to go ahead.'
        if state.get("email")
        else "If so, please share your work email address."
    )
    reply = interrupt({"kind": "offer", "prompt": prompt})
    update = heard(prompt, reply)
    if email := find_email(reply):
        update["email"] = email
    if is_no(reply):
        text = "Okay, I won't create a ticket. Is there anything else I can help with?"
        update["outbox"] = [text]
        update["history"].append(("assistant", text))
        return Command(update=update, goto="__end__")
    if is_yes(reply) or is_just_an_email(reply):
        return Command(update={**update, "after_email": "draft"}, goto="ask_issue")
    if not state.get("email") and looks_like_bad_email(reply):
        return Command(
            update={**update, "after_email": "draft", "email_attempts": 1}, goto="collect_email"
        )
    return Command(update=update, goto="route")  # a new topic: handle it as a fresh message
