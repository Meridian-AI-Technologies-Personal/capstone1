"""The M7 benchmark itself, checked against the real knowledge base (no network).

These guard the benchmark's quality: labels that match nothing, questions copied from the KB, or a
lopsided mix of styles would all make the comparison meaningless.
"""

import re
from pathlib import Path

import pytest

from app.rag.chunking import chunk_documents
from app.rag.evaluation import STYLES, label_cases, load_cases
from app.rag.ingest import load_documents

pytestmark = pytest.mark.integration

CASES = Path(__file__).resolve().parents[2] / "kb" / "eval" / "retrieval_set.jsonl"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.casefold()).strip()


@pytest.fixture(scope="module")
def cases():
    return load_cases(CASES)


@pytest.fixture(scope="module")
def chunks():
    return chunk_documents(load_documents())


def test_every_label_matches_at_least_one_chunk(cases, chunks):
    labels = label_cases(cases, chunks)
    assert len(labels) == len(cases)


def test_no_label_is_so_generic_that_most_of_the_kb_counts_as_relevant(cases, chunks):
    labels = label_cases(cases, chunks)
    too_loose = {cid: len(ids) for cid, ids in labels.items() if len(ids) > 10}
    assert not too_loose, f"labels matching more than 10 chunks make hits meaningless: {too_loose}"


def test_no_question_is_copied_from_a_faq_in_the_knowledge_base(cases, chunks):
    faq_questions = {norm(c.text_display.split("\n")[0]) for c in chunks if c.kind == "faq"}
    copied = [c.id for c in cases if norm(c.query) in faq_questions]
    assert not copied, f"these questions are verbatim FAQ entries, so they test nothing: {copied}"


def test_every_style_is_represented_and_the_hard_styles_dominate(cases):
    counts = {s: sum(1 for c in cases if c.style == s) for s in STYLES}
    assert all(n >= 5 for n in counts.values()), counts
    easy = counts["keyword"]
    assert easy <= len(cases) * 0.15, "the easy keyword-overlap control should stay a small share"


def test_the_benchmark_is_big_enough_and_spans_every_domain(cases, chunks):
    assert len(cases) >= 60
    domain_of = {c.doc_id: c.domain for c in chunks}
    covered = {domain_of[d] for case in cases for d in case.doc_ids}
    assert covered == {"IT", "HR", "Onboarding", "Payroll"}
