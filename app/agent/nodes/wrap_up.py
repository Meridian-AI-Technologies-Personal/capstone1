"""The fixed yes/no question after a ticket is created or shown: "no" ends the chat.

Interrupting nodes run again from the top when the user replies, so nothing before `interrupt`
may have side effects.
"""

from __future__ import annotations

from langgraph.types import Command, interrupt

from app.agent.parsing import is_continue, is_done, tokens
from app.agent.state import AgentState, heard

QUESTION = "Is there anything else I can help you with? (yes/no)"
RETRY = 'Please type "yes" or "no", or just ask your question.'
CONTINUE = "Sure. What can I help you with?"
GOODBYE = "You're welcome! I'm closing this chat now. Have a great day."


def anything_else(state: AgentState) -> Command:
    prompt = RETRY if state.get("route") == "anything_else" else QUESTION
    reply = interrupt({"kind": "more", "prompt": prompt})
    update = heard(prompt, reply)

    def finish(text: str, route: str) -> Command:
        update["outbox"] = [text]
        update["history"].append(("assistant", text))
        return Command(update={**update, "route": route}, goto="__end__")

    if is_continue(reply):
        return finish(CONTINUE, "continue")
    if is_done(reply):
        return finish(GOODBYE, "ended")
    if len(tokens(reply)) >= 3:
        return Command(update=update, goto="route")  # a new question: handle it as one
    return Command(update={**update, "route": "anything_else"}, goto="anything_else")
