"""Argument checks shared by every search entry point (dense, BM25, hybrid).

Failing loudly here is deliberate. A bad `k` or a mistyped domain that quietly returned an empty
list would be read by the agent as "the knowledge base has no answer" and open a needless ticket.
"""

from __future__ import annotations

from app.rag.models import DOMAINS


def check_k(k: object) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return k


def check_domain(domain: object) -> str | None:
    if domain is not None and domain not in DOMAINS:
        raise ValueError(
            f"unknown domain {domain!r}; expected one of {list(DOMAINS)} (case-sensitive)"
        )
    return domain  # type: ignore[return-value]
