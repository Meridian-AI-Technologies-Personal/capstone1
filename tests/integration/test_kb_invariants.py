"""Exact checks of the chunker against the real knowledge base (kb/raw).

These do not depend on estimates. They compare the chunker's output with kb/qa_pairs.json, which
is extracted independently from the same documents by scripts/export_qa_pairs.py.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from app.rag.chunking import MAX_TOKENS, chunk_documents, count_tokens
from app.rag.ingest import load_documents

pytestmark = pytest.mark.integration

QA_PATH = Path(__file__).resolve().parents[2] / "kb" / "qa_pairs.json"


@pytest.fixture(scope="module")
def chunks():
    return chunk_documents(load_documents())


@pytest.fixture(scope="module")
def qa_pairs():
    return json.loads(QA_PATH.read_text(encoding="utf-8"))


def test_faq_chunk_count_equals_qa_pairs(chunks, qa_pairs):
    faq = [c for c in chunks if c.kind == "faq"]
    assert len(faq) == len(qa_pairs) == 331


def test_every_qa_pair_is_exactly_one_chunk(chunks, qa_pairs):
    """Each (document, question) in qa_pairs.json is the heading of exactly one faq chunk."""
    expected = Counter((p["doc_id"], p["question"]) for p in qa_pairs)
    actual = Counter(
        (c.doc_id, c.section_path.split(" > ", 1)[1]) for c in chunks if c.kind == "faq"
    )
    assert actual == expected


def test_no_chunk_exceeds_the_token_limit(chunks):
    assert max(c.token_count for c in chunks) <= MAX_TOKENS


def test_token_counts_are_correct(chunks):
    for chunk in chunks[:50]:
        assert chunk.token_count == count_tokens(chunk.text_embed)


def test_chunk_ids_are_unique_across_the_whole_kb(chunks):
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_no_chunk_is_empty_or_a_bare_heading(chunks):
    for chunk in chunks:
        assert len(chunk.text_display.split()) >= 3, chunk.section_path
        assert not chunk.text_display.lstrip().startswith("#"), chunk.section_path


def test_every_document_produces_chunks(chunks):
    assert {c.doc_id for c in chunks} == {d.doc_id for d in load_documents()}


def test_policy_chunk_count_is_plausible(chunks):
    """About 165 titled sections plus intro-text chunks. Wide bounds catch gross mistakes only."""
    policy = [c for c in chunks if c.kind == "policy"]
    assert 150 <= len(policy) <= 260, len(policy)
