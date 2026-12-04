"""Write and revise ticket drafts, with a plain fallback if no model is available."""

from __future__ import annotations

import json
import logging
import re

from app.agent.nodes.classify import format_history
from app.agent.prompts import (
    DRAFT_SCHEMA,
    DRAFT_SYSTEM,
    DUPLICATE_SCHEMA,
    DUPLICATE_SYSTEM,
    REVISE_SCHEMA,
    REVISE_SYSTEM,
    UPDATE_SCHEMA,
    UPDATE_SYSTEM,
)
from app.llm.port import LLMClient, LLMError
from app.tickets.port import CATEGORIES, PRIORITIES

log = logging.getLogger(__name__)

MAX_SUMMARY = 120
MAX_DESCRIPTION = 4000
_CATEGORY_WORDS = {
    "Payroll": ("salary", "payslip", "payroll", "tax", "reimburse"),
    "Onboarding": ("joining", "onboard", "first day", "buddy"),
    "HR": ("leave", "holiday", "hr ", "benefit", "policy", "parking"),
    "IT": (
        "laptop",
        "vpn",
        "password",
        "monitor",
        "keyboard",
        "email",
        "wifi",
        "wi-fi",
        "software",
        "printer",
        "webcam",
        "headset",
        "display",
    ),
}


def _one_line(text: object) -> str:
    return " ".join(str(text or "").split())


def _clean(data: dict, fallback: dict) -> dict:
    """Never trust a reply blindly: enforce lengths and allowed values."""
    summary = " ".join(str(data.get("summary") or "").split())[:MAX_SUMMARY] or fallback["summary"]
    description = _one_line(data.get("description"))[:MAX_DESCRIPTION] or fallback["description"]
    category = data.get("category") if data.get("category") in CATEGORIES else fallback["category"]
    priority = data.get("priority") if data.get("priority") in PRIORITIES else fallback["priority"]
    return {
        "summary": summary,
        "description": description,
        "category": category,
        "priority": priority,
    }


def basic_draft(issue: str) -> dict:
    low = issue.casefold()
    category = next(
        (c for c, words in _CATEGORY_WORDS.items() if any(w in low for w in words)), "Other"
    )
    summary = " ".join(issue.split())[:90] or "Support request"
    return {
        "summary": summary,
        "description": _one_line(issue) or summary,
        "category": category,
        "priority": "Medium",
    }


def make_draft(llm: LLMClient, issue: str, history: list) -> dict:
    fallback = basic_draft(issue)
    user = f"Problem to report:\n{issue}\n\nConversation:\n{format_history(history, 12)}"
    try:
        data = llm.complete_json(DRAFT_SYSTEM, user, "ticket_draft", DRAFT_SCHEMA).data
    except LLMError as error:
        log.warning("ticket draft written without a model: %s", error)
        return fallback
    return _clean(data, fallback)


def revise_draft(llm: LLMClient, draft: dict, change: str) -> tuple[bool, dict]:
    """Return (changed, draft)."""
    content = {k: draft[k] for k in ("summary", "description", "category", "priority")}
    user = (
        f"Current ticket:\n{json.dumps(content, ensure_ascii=False)}\n\nEmployee's reply:\n{change}"
    )
    try:
        data = llm.complete_json(REVISE_SYSTEM, user, "ticket_revision", REVISE_SCHEMA).data
    except LLMError as error:
        log.warning("ticket revised without a model: %s", error)
        if change.strip().endswith("?"):
            return False, draft
        priority = next(
            (
                p
                for p in PRIORITIES
                if re.search(rf"\b{p}\b priority|priority\W+{p}\b", change, re.I)
            ),
            None,
        )
        added = f"{draft['description']} Additional detail: {_one_line(change)}"
        updated = {**draft, "description": added[:MAX_DESCRIPTION]}
        if priority:
            updated["priority"] = priority
        return True, updated
    if data.get("is_edit") is not True:
        return False, draft
    return True, {**draft, **_clean(data, draft)}


# A priority is changed only when the employee names it; the model never decides it.
_PRIORITY_REQUEST = re.compile(
    r"\b(?:(?:change|set|raise|lower|update|make|increase|reduce)\s+(?:the\s+|its\s+|it\s+)?)?"
    r"(?:priority\s*(?:to|:|=|as)?\s*(low|medium|high|critical)"
    r"|(low|medium|high|critical)\s+priority)\b",
    re.IGNORECASE,
)
_ONLY_ASKING = {
    "please",
    "to",
    "it",
    "the",
    "and",
    "also",
    "can",
    "you",
    "make",
    "change",
    "set",
    "of",
    "my",
    "ticket",
    "this",
    "update",
    "thanks",
    "a",
    "as",
}


def make_update(llm: LLMClient, message: str) -> dict:
    """{"comment": ..., "priority": ...} from what the employee asked for."""
    match = _PRIORITY_REQUEST.search(message)
    priority = (match.group(1) or match.group(2)).capitalize() if match else ""
    rest = _one_line(_PRIORITY_REQUEST.sub(" ", message))
    if set(re.findall(r"[a-z]+", rest.casefold())) <= _ONLY_ASKING:
        return {"comment": "", "priority": priority}
    try:
        data = llm.complete_json(UPDATE_SYSTEM, rest, "ticket_update", UPDATE_SCHEMA).data
        comment = _one_line(data.get("comment"))
    except LLMError as error:
        log.warning("update written without a model: %s", error)
        comment = rest  # keep what they said rather than lose it
    if not comment and not priority:
        comment = rest
    return {"comment": comment[:MAX_DESCRIPTION], "priority": priority}


_COMMON = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "for",
    "on",
    "in",
    "is",
    "my",
    "and",
    "with",
    "not",
    "issue",
    "problem",
    "request",
    "inquiry",
    "about",
    "regarding",
    "employee",
    "information",
}


def _title_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _COMMON


def find_duplicate(llm: LLMClient, draft: dict, open_tickets: list):
    """The open ticket that already covers this draft, or None."""
    new = _title_words(draft["summary"])
    for ticket in open_tickets:
        old = _title_words(ticket.summary)
        if new and old and len(new & old) / len(new | old) >= 0.75:
            return ticket
    if not open_tickets:
        return None
    listed = "\n".join(f"{t.key}: {t.summary}" for t in open_tickets[:20])
    user = f"New ticket:\n{draft['summary']}\n{draft['description']}\n\nOpen tickets:\n{listed}"
    try:
        data = llm.complete_json(DUPLICATE_SYSTEM, user, "duplicate_check", DUPLICATE_SCHEMA).data
    except LLMError as error:
        log.warning("duplicate check used titles only: %s", error)
        return None
    key = str(data.get("duplicate_key") or "").strip().upper()
    return next((t for t in open_tickets if t.key.upper() == key), None)
