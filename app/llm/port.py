"""What the application needs from a language model, independent of any provider."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    """The model could not give a usable reply (outage, timeout, refusal, malformed output)."""


@dataclass(frozen=True)
class LLMReply:
    data: dict  # the parsed JSON object
    model: str  # which model actually answered (the fallback may differ from the primary)


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str, schema_name: str, schema: dict) -> LLMReply:
        """Return a JSON object matching `schema`, or raise LLMError."""
        ...
