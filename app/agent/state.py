"""AgentState: what one conversation remembers. Plain data only, so any checkpointer can save it."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from app.core.kv import KV
from app.llm.port import LLMClient
from app.rag.service import AnswerService
from app.tickets.port import TicketPort


class AgentState(TypedDict, total=False):
    history: Annotated[list, operator.add]  # (role, text) pairs
    outbox: Annotated[list, operator.add]  # everything the agent has said, in order
    text: str  # the message being handled
    route: str  # label of the last decision, for traces and tests
    email: str  # asked once, then remembered for the whole conversation
    issue: str  # the problem a new ticket would describe
    after_email: str  # "draft", "status" or "update": what to do once the email is known
    email_attempts: int
    draft: dict  # ticket awaiting confirmation
    create_failed: bool
    create_attempted: bool  # a create call was made for this draft
    target: dict  # the existing ticket being updated
    change: dict  # the update awaiting confirmation: comment and priority
    update_failed: bool
    tickets: list  # tickets listed for the user to choose from
    wanted_key: str  # a ticket key the user mentioned
    sensitive_kind: str  # which contact a personal matter needs
    last_answer: dict  # what was just answered, so a follow-up can add to it


@dataclass(frozen=True)
class Deps:
    answers: AnswerService
    llm: LLMClient
    tickets: TicketPort
    cache: KV | None = None  # remembers how opening messages were routed
    cache_ttl: float = 3600.0


def say(text: str, **updates) -> dict:
    """A state update that sends `text` to the user."""
    return {"outbox": [text], "history": [("assistant", text)], **updates}


def heard(prompt: str, reply: str, **updates) -> dict:
    """A state update recording a question the graph paused on, and the user's reply to it."""
    return {"history": [("assistant", prompt), ("user", reply)], "text": reply, **updates}
