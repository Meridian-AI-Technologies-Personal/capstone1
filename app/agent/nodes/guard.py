"""Input limits, applied before anything reaches a model."""

from __future__ import annotations

MAX_MESSAGE_CHARS = 2000


def screen(text: str) -> str | None:
    """A reply to send instead of processing the message, or None if it is acceptable."""
    if not text.strip():
        return "I didn't catch anything. Please type your question."
    if len(text) > MAX_MESSAGE_CHARS:
        return f"That message is too long. Please keep it under {MAX_MESSAGE_CHARS} characters."
    return None
