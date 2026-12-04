"""Escalation gate (M9): are the retrieved chunks good enough to answer from?

Retrieval always returns something, even for a question the knowledge base cannot answer. This module
turns two retrieval scores into one of three verdicts:

    ANSWER    both signals are strong: the agent may answer from these chunks
    CHECK     in between: the LLM must confirm the chunks really answer the question,
              and if it is not sure, the question escalates
    ESCALATE  both signals are weak (or nothing usable came back): offer a ticket

The signals are the best cross-encoder score and the best vector similarity among the retrieved
chunks. Neither is a probability, and a topically close question the KB does not answer can score
high on both, so ANSWER is not proof: the grounded-answer step (a later milestone) must still refuse
when the text does not contain the answer.

The verdict is not the final decision. `resolve` applies the product rule: anything the agent is
unsure about becomes a ticket. It answers only when retrieval is not weak AND the grounded-answer
step has positively confirmed that the chunks contain the answer.

Safety rules ("if unsure, escalate"):
  - A missing signal (embedding service or reranker down) can never produce ANSWER.
  - No chunks, or no signal at all, is ESCALATE.

The thresholds come from scripts/calibrate_confidence.py and are tied to the embedding model, the
reranker model and the number of chunks retrieved (CALIBRATED_K). Recalibrate if any of them change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from app.rag.models import RetrievedChunk

CALIBRATED_K = 5  # the signals are the best scores among this many retrieved chunks


class Verdict(str, Enum):
    ANSWER = "answer"
    CHECK = "check"
    ESCALATE = "escalate"


class Resolution(str, Enum):
    ANSWER = "answer"
    TICKET = "ticket"  # offer a ticket; creating it still needs the user's confirmation


@dataclass(frozen=True)
class Thresholds:
    rerank_low: float
    rerank_high: float
    dense_low: float
    dense_high: float

    def __post_init__(self) -> None:
        if self.rerank_low > self.rerank_high:
            raise ValueError(
                f"rerank_low ({self.rerank_low}) is above rerank_high ({self.rerank_high})"
            )
        if self.dense_low > self.dense_high:
            raise ValueError(
                f"dense_low ({self.dense_low}) is above dense_high ({self.dense_high})"
            )


@dataclass(frozen=True)
class Signals:
    rerank: float | None  # best cross-encoder score, None if the reranker did not run
    dense: float | None  # best cosine similarity, None if vector search did not run


@dataclass(frozen=True)
class Assessment:
    verdict: Verdict
    signals: Signals
    reason: str  # one plain sentence, safe to log and to show in a trace


def signals_from(chunks: Sequence[RetrievedChunk]) -> Signals:
    rerank = [c.rerank_score for c in chunks if c.rerank_score is not None]
    dense = [c.dense_score for c in chunks if c.dense_score is not None]
    return Signals(rerank=max(rerank, default=None), dense=max(dense, default=None))


def decide(signals: Signals, thresholds: Thresholds) -> Assessment:
    t = thresholds
    available = [
        (name, value, low, high)
        for name, value, low, high in (
            ("rerank", signals.rerank, t.rerank_low, t.rerank_high),
            ("similarity", signals.dense, t.dense_low, t.dense_high),
        )
        if value is not None
    ]
    if not available:
        return Assessment(Verdict.ESCALATE, signals, "no relevance signal is available")

    described = ", ".join(f"{name} {value:.2f}" for name, value, _, _ in available)
    if all(value < low for _, value, low, _ in available):
        return Assessment(Verdict.ESCALATE, signals, f"weak match ({described})")
    if len(available) < 2:
        return Assessment(
            Verdict.CHECK, signals, f"only one signal available ({described}), so it needs checking"
        )
    if all(value >= high for _, value, _, high in available):
        return Assessment(Verdict.ANSWER, signals, f"strong match ({described})")
    return Assessment(Verdict.CHECK, signals, f"uncertain match ({described})")


def assess(chunks: Sequence[RetrievedChunk], thresholds: Thresholds) -> Assessment:
    """The verdict for one search result. Pass the CALIBRATED_K chunks the retriever returned."""
    if not chunks:
        return Assessment(Verdict.ESCALATE, Signals(None, None), "nothing was retrieved")
    return decide(signals_from(chunks), thresholds)


def resolve(assessment: Assessment, grounded: bool | None) -> Resolution:
    """The final decision: answer the question, or offer a ticket.

    `grounded` is what the grounded-answer step concluded about the retrieved chunks:
    True means it confirmed they contain the answer, False means they do not, and None means it
    could not tell, failed or did not run. Only a real True counts, so a model reply such as the
    string "yes" or "unsure" cannot slip through as confirmation.
    """
    if assessment.verdict is not Verdict.ESCALATE and grounded is True:
        return Resolution.ANSWER
    return Resolution.TICKET
