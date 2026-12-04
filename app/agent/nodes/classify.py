"""Intent classification (structured output), with keyword rules if no model is available."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
from dataclasses import dataclass

from app.agent.parsing import tokens
from app.agent.prompts import CLASSIFY_SCHEMA, CLASSIFY_SYSTEM
from app.agent.sensitive import KINDS
from app.core.kv import KV
from app.llm.port import LLMClient, LLMError

log = logging.getLogger(__name__)

INTENTS = tuple(CLASSIFY_SCHEMA["properties"]["intent"]["enum"])
_SMALLTALK_WORDS = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank",
    "you",
    "bye",
    "goodbye",
    "good",
    "morning",
    "afternoon",
    "evening",
    "no",
    "ok",
    "okay",
    "cool",
    "great",
    "that",
    "is",
    "all",
    "i",
    "needed",
    "there",
    "how",
    "are",
}


# Words that actually ask for a ticket. A problem description without any of them goes to the
# knowledge base first, whatever the model thinks.
_TICKET_WORDS = (
    "ticket",
    "raise",
    "log",
    "create",
    "open",
    "file",
    "report",
    "escalate",
    "request",
)
_ASKS_FOR_TICKET = re.compile(r"\b(" + "|".join(_TICKET_WORDS) + r")\b", re.IGNORECASE)
# A request to change an existing ticket, as opposed to asking for news about it.
_ASKS_TO_UPDATE = re.compile(
    r"^\W*(?:(?:please|can you|could you|i want to|i need to|i would like to|i'd like to)\s+)*"
    r"(?:(?:update|edit|modify|change|amend)\b[^?]*\bticket|add\b[^?]*\bto\b[^?]*\bticket)",
    re.IGNORECASE,
)
_CHANGE_WORDS = re.compile(r"\b(update|add|change|edit|modify|amend|append)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Classification:
    intent: str
    question: str  # standalone version of the message
    issue: str = ""  # for create_ticket: the problem, if one was given
    wants_more: bool = False  # asks for more on the previous answer
    sensitive: str = ""  # "distress", "harassment" or "misconduct"


def format_history(history: list, limit: int = 8) -> str:
    return "\n".join(f"{role}: {text[:600]}" for role, text in history[-limit:])


def by_rules(text: str) -> Classification:
    """Used for plain greetings, and as the fallback when the model cannot be reached."""
    words = tokens(text)
    low = text.casefold()
    if words and set(words) <= _SMALLTALK_WORDS:
        return Classification("smalltalk", text)
    if _ASKS_TO_UPDATE.search(text):
        return Classification("update_ticket", text)
    if re.search(
        r"\b(status|update|updates|progress)\b.*\bticket|\bticket.*\b(status|update)|where is my ticket",
        low,
    ):
        return Classification("ticket_status", text)
    if re.search(r"\b(create|raise|log|open)\b.*\b(ticket|issue|request)\b", low):
        return Classification("create_ticket", text, text)
    return Classification("kb_question", text)


def classify(
    llm: LLMClient, text: str, history: list, cache: KV | None = None, ttl: float = 3600.0
) -> Classification:
    """`cache` remembers how the model routed an opening message, which never depends on history."""
    rules = by_rules(text)
    if rules.intent == "smalltalk":
        return rules  # no need to pay for a model call
    from app.rag.cache import cache_key  # the same wording rules as the answer cache

    # Only an opening message, and never one containing an address: the stored result repeats it.
    cacheable = cache is not None and len(history) <= 1 and "@" not in text
    key = "route:" + hashlib.sha256(cache_key(text).encode()).hexdigest() if cacheable else ""
    if key:
        try:
            if raw := cache.get(key):
                return Classification(**json.loads(raw))
        except Exception as error:  # a damaged or unreachable entry is just a miss
            log.warning("route cache lookup failed (%s)", type(error).__name__)
    result = _classify_with_model(llm, text, history, rules)
    if key and result is not rules:
        try:
            cache.set(key, json.dumps(dataclasses.asdict(result)), ttl)
        except Exception as error:
            log.warning("route cache store failed (%s)", type(error).__name__)
    return result


def _classify_with_model(
    llm: LLMClient, text: str, history: list, rules: Classification
) -> Classification:
    user = f"Conversation so far:\n{format_history(history[:-1]) or '(none)'}\n\nLatest message:\n{text}"
    try:
        data = llm.complete_json(CLASSIFY_SYSTEM, user, "route", CLASSIFY_SCHEMA).data
    except LLMError as error:
        log.warning("classification fell back to keyword rules: %s", error)
        return rules
    intent = data.get("intent")
    if intent not in INTENTS:
        return rules
    question = str(data.get("question") or "").strip() or text
    if intent == "create_ticket" and not _ASKS_FOR_TICKET.search(text):
        intent = "kb_question"
    if _ASKS_TO_UPDATE.search(text):
        intent = "update_ticket"
    elif intent == "update_ticket" and not _CHANGE_WORDS.search(text):
        intent = "ticket_status"
    return Classification(
        intent,
        question[:2000],
        str(data.get("issue") or "").strip(),
        data.get("wants_more") is True,
        data.get("sensitive") if data.get("sensitive") in KINDS else "",
    )
