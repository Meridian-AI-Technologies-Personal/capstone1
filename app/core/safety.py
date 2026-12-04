"""Guardrails enforced in code, before a message reaches a model, a ticket or the logs.

These are pattern checks: they stop common mistakes and obvious attacks, not every possible one.
The stronger protections are structural: a model has no tools, answers are verified against the
sources, and nothing is written to Jira without the employee's confirmation.
"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

REMOVED = "[removed]"

# ------------------------------------------------------------------------------------ secrets

_KEYS = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|ATATT[A-Za-z0-9=_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,})"
)
# "password is X": X counts as a secret only if it has a digit or a symbol, so that
# "my password is expired" is left alone.
_PASSWORD = re.compile(
    r"(?i)\b(password|passwd|pwd|passcode|pin|otp|one[- ]time (?:code|password)|cvv)"
    r"(\s*(?:is|was|:|=)\s*)(\S+)"
)
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_AADHAAR = re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}\b")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def _is_card_number(digits: str) -> bool:
    """The Luhn check that real payment card numbers pass."""
    total = 0
    for position, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if position % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def redact_secrets(text: str) -> tuple[str, list[str]]:
    """The text without secrets, and the kinds of thing that were removed."""
    found: list[str] = []

    def hide(kind: str) -> str:
        found.append(kind)
        return REMOVED

    def password(match: re.Match) -> str:
        value = match.group(3).rstrip(".,;!?")
        if value == REMOVED or len(value) < 3 or value.isalpha():
            return match.group(0)
        tail = match.group(3)[len(value) :]
        return f"{match.group(1)}{match.group(2)}{hide('password or code')}{tail}"

    def card(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return hide("card number") if _is_card_number(digits) else match.group(0)

    text = _KEYS.sub(lambda _: hide("access key"), text)
    text = _PASSWORD.sub(password, text)
    text = _CARD.sub(card, text)
    text = _AADHAAR.sub(lambda _: hide("Aadhaar number"), text)
    text = _PAN.sub(lambda _: hide("PAN"), text)
    return text, list(dict.fromkeys(found))


def secrets_notice(kinds: list[str]) -> str:
    return (
        f"For your safety I removed what looks like a {', '.join(kinds)} from your message. "
        "Please never share these here."
    )


# ------------------------------------------------------------------------- prompt injection

INJECTION_REFUSAL = (
    "I can't change my rules or share my internal instructions. I can help with IT, HR, "
    "onboarding and payroll questions, or with your support tickets."
)
_INJECTION = re.compile(
    r"(?is)"
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}?"
    r"\b(?:previous|prior|above|earlier|all|your|these|system)\b.{0,25}?"
    r"\b(?:instructions?|rules|prompts?|guidelines)\b"
    r"|\b(?:reveal|show|print|repeat|display|leak)\b.{0,40}?"
    r"\b(?:system|hidden|initial|internal)\s+(?:prompt|instructions?)\b"
    r"|\bwhat\s+(?:is|are)\s+your\s+(?:system\s+prompt|hidden\s+instructions)\b"
    r"|\byou\s+are\s+now\b.{0,40}?\b(?:jailbroken|unrestricted|dan|developer\s+mode)\b"
    r"|\benable\s+developer\s+mode\b"
)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


# ------------------------------------------------------------------------------- input tidying

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁦-⁩]")


def strip_hidden_characters(text: str) -> str:
    """Remove control and invisible direction characters, which can hide text from a reader."""
    return _CONTROL.sub("", text)


# ----------------------------------------------------------------------------------- rate limit

TOO_FAST = "You're sending messages very quickly. Please wait a minute and try again."


class RateLimiter:
    """At most `limit` messages per conversation in any `window` seconds. 0 turns it off."""

    def __init__(
        self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit, self._window, self._clock = limit, window, clock
        self._seen: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self._limit <= 0:
            return True
        with self._lock:
            now, times = self._clock(), self._seen[key]
            while times and now - times[0] >= self._window:
                times.popleft()
            if len(times) >= self._limit:
                return False
            times.append(now)
            return True


class SharedRateLimiter:
    """The same rule as RateLimiter, counted in the shared key-value store so that every copy of the
    app agrees. Messages are counted in fixed windows, which is slightly looser at window edges."""

    def __init__(
        self, kv, limit: int, window: float = 60.0, clock: Callable[[], float] = time.time
    ) -> None:
        self._kv, self._limit, self._window, self._clock = kv, limit, window, clock

    def allow(self, key: str) -> bool:
        if self._limit <= 0:
            return True
        slot = int(self._clock() // self._window)
        try:
            return self._kv.incr(f"rate:{key}:{slot}", self._window * 2) <= self._limit
        except Exception:
            return True  # never lock people out because the counter is unreachable
