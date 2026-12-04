"""One question in, one decision out: answer from the knowledge base, or offer a ticket.

retrieve -> escalation gate -> grounded answer (skipped when the gate already says escalate)
-> resolve. This is the single entry point the agent will call for knowledge-base questions.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from langsmith import traceable

from app.core.config import Settings, get_settings
from app.llm.client import FallbackLLMClient, OpenAIChatClient
from app.llm.port import LLMError
from app.rag.answerer import GroundedAnswerer
from app.rag.confidence import (
    CALIBRATED_K,
    Assessment,
    Resolution,
    Thresholds,
    Verdict,
    assess,
    resolve,
)
from app.rag.reranker import RerankingRetriever, open_reranking_retriever

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
TICKET_OFFER = (
    "I don't have a confirmed answer to that in the knowledge base. "
    "I can raise a support ticket so the right team can help. Would you like me to do that?"
)
UNAVAILABLE_OFFER = (
    "I'm having trouble checking the knowledge base right now, so please try again later. "
    "Or I can raise a support ticket so the right team can help. Would you like me to do that?"
)
NOTHING_MORE = (
    "That's everything I can confirm from the knowledge base on this. I can raise a support ticket "
    "if you need more detail. Would you like me to do that?"
)
MORE_SEARCH_K = 20  # a follow-up looks further down the results than a first answer


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if len(w) > 2 or w.isdigit()}


def only_new(answer: str, told: str) -> str:
    """The sentences of `answer` that do not mostly repeat a sentence already told."""
    earlier = [_words(s) for s in _SENTENCE.split(told) if s.strip()]
    kept = []
    for sentence in _SENTENCE.split(answer.strip()):
        words = _words(sentence)
        if words and all(len(words & old) / len(words) < 0.75 for old in earlier):
            kept.append(sentence)
    return " ".join(kept)


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    section: str
    chunk_id: str = ""


@dataclass(frozen=True)
class Reply:
    resolution: Resolution
    text: str
    sources: tuple[Source, ...]  # only for answers
    verdict: Verdict  # what the retrieval gate said
    reason: str  # why this decision was taken (for traces and the ticket description)
    degraded: bool  # True if part of retrieval ran in reduced mode
    model: str  # the model that replied, empty if none was called or all failed
    milliseconds: float


class AnswerService:
    def __init__(
        self, retriever: RerankingRetriever, answerer: GroundedAnswerer, thresholds: Thresholds
    ) -> None:
        self._retriever = retriever
        self._answerer = answerer
        self._thresholds = thresholds

    @traceable(run_type="chain", name="knowledge-base answer")
    def ask(self, question: str) -> Reply:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question is longer than {MAX_QUESTION_CHARS} characters")

        started = time.perf_counter()
        outcome = self._retriever.search_detailed(question, k=CALIBRATED_K)
        assessment: Assessment = assess(outcome.chunks, self._thresholds)

        grounded, text, cited, model = None, TICKET_OFFER, (), ""
        reason = assessment.reason
        if assessment.verdict is not Verdict.ESCALATE:
            try:
                result = self._answerer.answer(question, outcome.chunks)
            except LLMError as error:
                log.error("grounded answer unavailable: %s", error)
                text, reason = UNAVAILABLE_OFFER, str(error)
            else:
                grounded, reason, model = result.grounded, result.reason, result.model
                if result.grounded is True:
                    text = result.text
                    cited = tuple(
                        Source(c.doc_id, c.title, c.section_path, c.chunk_id) for c in result.cited
                    )

        resolution = resolve(assessment, grounded)
        return Reply(
            resolution=resolution,
            text=text,
            sources=cited if resolution is Resolution.ANSWER else (),
            verdict=assessment.verdict,
            reason=reason,
            degraded=outcome.degraded,
            model=model,
            milliseconds=(time.perf_counter() - started) * 1000,
        )

    @traceable(run_type="chain", name="knowledge-base follow-up")
    def ask_more(
        self, question: str, already_told: str, shown: Sequence[str], documents: Sequence[str]
    ) -> Reply:
        """Further information from the same documents, from sections not used yet.

        `resolution` is ANSWER only when there is something new and it passes the usual checks.
        """
        started = time.perf_counter()
        outcome = self._retriever.search_detailed(question[:MAX_QUESTION_CHARS], k=MORE_SEARCH_K)
        unused = [
            hit
            for hit in outcome.chunks
            if hit.chunk.doc_id in documents and hit.chunk.chunk_id not in shown
        ][:CALIBRATED_K]
        text, cited, model, grounded = NOTHING_MORE, (), "", False
        reason = "no unused section in the same documents"
        if unused:
            try:
                result = self._answerer.answer(question, unused, already_told=already_told)
            except LLMError as error:
                log.error("follow-up answer unavailable: %s", error)
                text, reason = UNAVAILABLE_OFFER, str(error)
            else:
                reason, model = result.reason, result.model
                fresh = only_new(result.text, already_told) if result.grounded is True else ""
                if fresh:
                    grounded, text = True, fresh
                    cited = tuple(
                        Source(c.doc_id, c.title, c.section_path, c.chunk_id) for c in result.cited
                    )
        return Reply(
            resolution=Resolution.ANSWER if grounded else Resolution.TICKET,
            text=text,
            sources=cited,
            verdict=Verdict.CHECK,
            reason=reason,
            degraded=outcome.degraded,
            model=model,
            milliseconds=(time.perf_counter() - started) * 1000,
        )


def open_answer_service(settings: Settings | None = None, meter=None) -> AnswerService:
    settings = settings or get_settings()
    key = settings.openai_api_key.get_secret_value()
    names = dict.fromkeys(
        n for n in (settings.llm_model, settings.llm_fallback_model) if n
    )  # no repeats
    llm = FallbackLLMClient(
        *[
            OpenAIChatClient(key, name, timeout=settings.llm_timeout_seconds, meter=meter)
            for name in names
        ]
    )
    return AnswerService(
        open_reranking_retriever(settings), GroundedAnswerer(llm), settings.confidence_thresholds
    )
