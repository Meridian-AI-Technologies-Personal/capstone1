"""Checks against the REAL index built with OpenAI embeddings. Skipped unless the index exists.

Build it first:  python -m scripts.build_kb
Run:             python -m pytest tests/integration/test_dense_live.py -q
Each query costs a tiny embedding call, but results are cached on disk after the first run.
"""

import json
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.rag.retriever import open_dense_retriever
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError

pytestmark = [pytest.mark.integration, pytest.mark.live]

GOLDEN = Path(__file__).resolve().parents[2] / "kb" / "eval" / "golden_set.jsonl"


@pytest.fixture(scope="module")
def retriever():
    settings = get_settings()
    if not settings.openai_api_key.get_secret_value():
        pytest.skip("OPENAI_API_KEY is not set")
    try:
        found = open_dense_retriever(settings)
        found.search("test")
    except (IndexNotBuiltError, IndexMismatchError) as error:
        pytest.skip(f"index not ready: {error}")
    return found


def test_password_question_returns_the_password_document_first_page(retriever):
    docs = [r.chunk.doc_id for r in retriever.search("How do I reset my password?", k=3)]
    assert "IT-01" in docs


def test_a_paraphrase_with_no_shared_words_still_finds_the_right_document(retriever):
    """The point of dense search: 'forgot my pw' shares no keyword with 'reset your password'."""
    docs = [r.chunk.doc_id for r in retriever.search("forgot my pw how do i change it", k=5)]
    assert "IT-01" in docs


def test_domain_filter_with_real_vectors(retriever):
    results = retriever.search("how many days do I get", k=5, domain="HR")
    assert results and {r.chunk.domain for r in results} == {"HR"}


def test_first_look_at_recall_on_the_golden_set(retriever):
    """A smoke check, not the evaluation (that is M7): most answerable queries should hit."""
    rows = [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    answerable = [r for r in rows if r["route"] == "rag_answer"]
    hits = sum(
        any(hit.chunk.doc_id in row["docs"] for hit in retriever.search(row["query"], k=5))
        for row in answerable
    )
    recall = hits / len(answerable)
    print(f"\ndense-only Recall@5 on {len(answerable)} answerable queries: {recall:.3f}")
    assert recall >= 0.70, "dense search alone should already find most answers"
