"""Greeting, thanks, out-of-scope and clarification replies. Fixed text: nothing to hallucinate."""

from __future__ import annotations

from app.agent.parsing import tokens
from app.agent.state import AgentState, say

SCOPE = "I can help with IT, HR, onboarding and payroll questions, raise or update a support ticket, or check its status."


def smalltalk(state: AgentState) -> dict:
    words = set(tokens(state["text"]))
    if state.get("route") == "out_of_scope":
        return say(f"Sorry, that's outside what I can help with. {SCOPE}")
    if state.get("route") == "ambiguous":
        return say(
            "Could you tell me a bit more? For example, which system or policy is it about, and what "
            "happens or what do you need?"
        )
    if words & {"thanks", "thank", "bye", "goodbye"} or "no" in words:
        return say("You're welcome! Have a great day.")
    return say(f"Hello! I'm SmartDesk AI. {SCOPE} What do you need?")
