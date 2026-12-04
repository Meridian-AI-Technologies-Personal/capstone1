"""HUMAN IN THE LOOP: pause with the draft; resume on yes, an edit, or no.

Only `parsing.is_yes` (or a retry after a failed attempt) leads to creation. No model output and no
instruction inside a message can skip this step: it is the only edge into the create node.
"""

from __future__ import annotations

from langgraph.types import Command, interrupt

from app.agent.drafting import revise_draft
from app.agent.parsing import find_email, is_no, is_retry, is_yes
from app.agent.state import AgentState, Deps, heard


def render_draft(draft: dict, email: str) -> str:
    return (
        f"  Title: {draft['summary']}\n  Description: {draft['description']}\n"
        f"  Category: {draft['category']}\n  Priority: {draft['priority']}\n  Email: {email}"
    )


def confirm(state: AgentState, deps: Deps) -> Command:
    question = (
        'Say "try again" to retry, tell me what to change, or "no" to cancel.'
        if state.get("create_failed")
        else 'Shall I create this ticket? Reply "yes", tell me what to change, or "no" to cancel.'
    )
    prompt = f"{render_draft(state['draft'], state['email'])}\n\n{question}"
    reply = interrupt({"kind": "confirm", "prompt": prompt})
    update = heard(prompt, reply)

    if is_yes(reply) or (state.get("create_failed") and is_retry(reply)):
        return Command(update=update, goto="create")
    if is_no(reply):
        text = (
            "Okay, I haven't created a ticket. I've kept the details in case you change your mind."
        )
        update["outbox"] = [text]
        update["history"].append(("assistant", text))
        return Command(update={**update, "create_failed": False}, goto="__end__")

    new_email = find_email(reply)
    if "@" in reply and not new_email:  # a mistyped address must not slip into the ticket
        note = (
            f"That email address isn't valid, so the ticket still uses {state['email']}. "
            "Please type it like name@company.com."
        )
        update["outbox"] = [note]
        update["history"].append(("assistant", note))
        return Command(update=update, goto="confirm")
    changed, draft = revise_draft(deps.llm, state["draft"], reply)
    if new_email and new_email != state["email"]:
        update["email"], changed = new_email, True
    note = (
        "I've updated the ticket:"
        if changed
        else "Nothing has been created yet. This is the ticket waiting for you:"
    )
    update["outbox"] = [note]
    update["history"].append(("assistant", note))
    return Command(update={**update, "draft": draft}, goto="confirm")
