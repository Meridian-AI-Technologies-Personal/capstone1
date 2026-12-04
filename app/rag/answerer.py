"""Grounded answering: the model writes the answer, and code checks it against the sources.

A model saying "this is supported" is a claim, not proof. `verify` accepts a reply only when
  1. the model says the sources answer the question,
  2. every quote it gives really appears in the source it cites, and
  3. every number, email address and link in the answer appears in a cited source.
Anything else is "not confirmed", which `confidence.resolve` turns into a ticket offer.

What these checks cannot catch: a faithful quote used to draw a wrong conclusion in words. The
evaluation (scripts/eval_answers.py) measures how often that happens.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.agent.prompts import GROUNDED_SCHEMA, GROUNDED_SYSTEM, MORE_SYSTEM
from app.llm.port import LLMClient, LLMError
from app.rag.models import Chunk, RetrievedChunk

MIN_QUOTE_CHARS = 8
# What the model writes in `missing` when the sources state everything asked. A reply without the
# field (an older cached reply, a test double) is treated the same way.
_NOTHING_MISSING = {
    "",
    "nothing",
    "none",
    "n/a",
    "nothing is missing",
    "nothing missing",
    "no gap",
    "nil",
}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(
    r"(?:https?://|www\.)[^\s)\]>\"'`*]+|\b[\w-]+(?:\.[\w-]+)*\.example(?:\.com)?\b(?:/[^\s)\]>\"'`*]*)?"
)
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")


@dataclass(frozen=True)
class GroundedAnswer:
    grounded: bool | None  # True: confirmed. False: model says no. None: could not confirm.
    text: str  # the answer, only when grounded is True
    cited: tuple[Chunk, ...]  # chunks behind the answer, only when grounded is True
    reason: str  # why, in one plain sentence, for logs and traces
    model: str = ""
    repairable: bool = (
        False  # rejected for a slip the model can correct (a misquote, an invented figure)
    )


def _normalise(text: str) -> str:
    """For quote matching: ignore case, markdown marks, table pipes, curly quotes and spacing."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[*`]", "", text)  # emphasis marks vanish, so "**Name**." matches "Name."
    text = re.sub(r"[#|>]", " ", text)  # headings and table pipes separate words
    text = re.sub(r"(?m)^\s*-\s+", " ", text)
    return re.sub(r"\s+", " ", text).casefold().strip()


_TWENTY_FOUR_HOUR = re.compile(r"^(1[3-9]|2[0-3]):([0-5]\d)$")


def _with_twelve_hour_times(facts: set[str]) -> set[str]:
    """16:30 in a source also permits 4:30 in an answer: the same time, written the other way."""
    extra = set()
    for fact in facts:
        if match := _TWENTY_FOUR_HOUR.match(fact):
            extra.add(f"{int(match.group(1)) - 12}:{match.group(2)}")
    return facts | extra


def _facts(text: str) -> set[str]:
    """The checkable facts in a text: emails, links and numbers, in a comparable form."""
    text = _LIST_MARKER.sub(
        "", text.replace("\\", "/")
    ).casefold()  # a folder path counts as a link
    facts = {e.rstrip(".") for e in _EMAIL.findall(text)}
    text = _EMAIL.sub(" ", text)
    facts |= {re.sub(r"^(https?://)", "", u).rstrip(".,;:/") for u in _URL.findall(text)}
    text = _URL.sub(" ", text)
    facts |= {n.replace(",", "") for n in _NUMBER.findall(text)}
    return facts


def _unconfirmed(reason: str, model: str, repairable: bool = False) -> GroundedAnswer:
    return GroundedAnswer(None, "", (), reason, model, repairable)


def verify(
    data: dict, question: str, chunks: Sequence[RetrievedChunk], model: str = ""
) -> GroundedAnswer:
    """Check the model's reply against the chunks it was shown."""
    supported = data.get("supported")
    gap = str(data.get("missing") or "").strip().strip(".\"'").casefold()
    if supported is True and gap not in _NOTHING_MISSING:
        # The model itself says part of the question is not answered by the sources.
        return GroundedAnswer(
            False, "", (), f"the sources do not state: {str(data['missing']).strip()[:120]}", model
        )
    if supported is False:
        return GroundedAnswer(False, "", (), "the model found no answer in the sources", model)
    if supported is not True:
        return _unconfirmed("the reply did not say clearly whether the sources answer it", model)

    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return _unconfirmed("the reply claimed support but gave no answer", model)
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return _unconfirmed("the reply gave no evidence", model)

    cited: dict[str, Chunk] = {}
    for item in evidence:
        source = item.get("source") if isinstance(item, dict) else None
        quote = item.get("quote") if isinstance(item, dict) else None
        if type(source) is not int or not 1 <= source <= len(chunks):
            return _unconfirmed("the reply cited a source that does not exist", model)
        if not isinstance(quote, str) or len(_normalise(quote)) < MIN_QUOTE_CHARS:
            return _unconfirmed("the reply gave an empty or trivial quote", model, repairable=True)
        chunk = chunks[source - 1].chunk
        if _normalise(quote) not in _normalise(chunk.text_embed):
            return _unconfirmed(
                f"a quote does not appear in source {source}", model, repairable=True
            )
        cited[chunk.chunk_id] = chunk

    allowed = _facts(question)
    for chunk in cited.values():
        allowed |= _facts(chunk.text_embed)
    invented = sorted(_facts(answer) - _with_twelve_hour_times(allowed))
    if invented:
        return _unconfirmed(
            f"the answer contains details not in the cited sources: {', '.join(invented)}",
            model,
            repairable=True,
        )

    return GroundedAnswer(
        True, answer.strip(), tuple(cited.values()), "confirmed by quotes from the sources", model
    )


def build_user_message(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    def clean(text: str) -> str:  # a source or question must not be able to close its own tag
        return re.sub(r"</?\s*(source|question)\b", "(tag)", text, flags=re.IGNORECASE)

    sources = "\n\n".join(
        f'<source number="{number}">\n{clean(hit.chunk.text_embed)}\n</source>'
        for number, hit in enumerate(chunks, start=1)
    )
    return f"{sources}\n\n<question>\n{clean(question)}\n</question>"


class GroundedAnswerer:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def answer(
        self, question: str, chunks: Sequence[RetrievedChunk], already_told: str = ""
    ) -> GroundedAnswer:
        """Raises LLMError if no model can reply; the caller treats that as "not confirmed".

        With `already_told`, only information that adds to it is wanted. The same checks apply.
        """
        if not chunks:
            return _unconfirmed("there are no sources to answer from", "")
        system, user = GROUNDED_SYSTEM, build_user_message(question, chunks)
        if already_told:
            told = re.sub(r"</?\s*already_told\b", "(tag)", already_told, flags=re.IGNORECASE)
            system, user = MORE_SYSTEM, f"<already_told>\n{told}\n</already_told>\n\n{user}"
        reply = self._llm.complete_json(system, user, "grounded_answer", GROUNDED_SCHEMA)
        result = verify(reply.data, question, chunks, reply.model)
        if result.grounded is not None or not result.repairable:
            return result
        # A misquote or an invented figure is often a one-off slip. Tell the model what was wrong and
        # let it try once more; the same checks apply to the second reply, and if it fails too the
        # question goes to a ticket as before. Costs a second call only when the first was rejected.
        correction = (
            f"{user}\n\n<correction>\nYour previous reply was rejected: {result.reason}. Reply again. "
            "Copy each quote exactly from one source. Write numbers, times and links exactly as the "
            "sources do, and never add, subtract or convert them. If you cannot answer within these "
            "rules, set supported to false.\n</correction>"
        )
        try:
            retry = self._llm.complete_json(
                system, correction, "grounded_answer_repair", GROUNDED_SCHEMA
            )
        except LLMError:
            return result
        repaired = verify(retry.data, question, chunks, retry.model)
        return repaired if repaired.grounded is not None else result
