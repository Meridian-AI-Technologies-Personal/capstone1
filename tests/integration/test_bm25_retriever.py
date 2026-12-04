"""BM25 on the REAL knowledge base. Fully offline, no key, takes about a second."""

import json
import statistics
from pathlib import Path

import pytest

from app.rag.bm25 import BM25Index
from app.rag.chunking import chunk_documents
from app.rag.ingest import build_bm25_index, load_documents
from app.rag.retriever import BM25Retriever

pytestmark = pytest.mark.integration

GOLDEN = Path(__file__).resolve().parents[2] / "kb" / "eval" / "golden_set.jsonl"


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(BM25Index(chunk_documents(load_documents())))


@pytest.mark.parametrize(
    "query, expected_docs",
    [
        ("UDP port 51820", {"IT-03"}),
        ("receipt Rs 500", {"HR-04"}),
        ("DDMMYYYY payslip password", {"PAY-01"}),
        ("Section 80C", {"PAY-03"}),
        ("60 days compensatory off", {"HR-02", "HR-13"}),
        ("S: drive files.meridian.example.com", {"IT-08"}),
    ],
)
def test_exact_terms_find_the_right_document_at_rank_one(retriever, query, expected_docs):
    """The reason BM25 exists: numbers, codes and names that embeddings blur."""
    assert retriever.search(query, k=1)[0].chunk.doc_id in expected_docs


def test_results_carry_only_a_bm25_score(retriever):
    results = retriever.search("vpn timed out", k=3)
    assert len(results) == 3
    assert all(r.bm25_score and r.bm25_score > 0 for r in results)
    assert all(r.dense_score is None and r.rerank_score is None for r in results)


def test_domain_filter_on_the_real_kb(retriever):
    for domain in ("IT", "HR", "Onboarding", "Payroll"):
        results = retriever.search("how many days", k=10, domain=domain)
        assert results and {r.chunk.domain for r in results} == {domain}


def test_a_query_with_no_keyword_overlap_returns_nothing(retriever):
    assert retriever.search("zzzz qqqq xxxx") == []


def test_empty_query_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("  ")


def test_bm25_alone_is_strong_on_the_golden_set(retriever):
    """Measured at Recall@5 0.986 and MRR 0.961 when written. The floors leave some margin.

    This is a guard against regressions (for example a tokenizer change that quietly makes
    search worse), not the evaluation itself. That is milestone M7.
    """
    rows = [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    answerable = [r for r in rows if r["route"] == "rag_answer"]
    reciprocal, hits = [], 0
    for row in answerable:
        ranks = [r.chunk.doc_id in row["docs"] for r in retriever.search(row["query"], k=10)]
        first = next((i for i, hit in enumerate(ranks, 1) if hit), None)
        reciprocal.append(1 / first if first else 0.0)
        hits += bool(first and first <= 5)
    recall_at_5 = hits / len(answerable)
    mrr = statistics.mean(reciprocal)
    print(f"\nBM25 only: Recall@5 {recall_at_5:.3f}  MRR {mrr:.3f}  ({len(answerable)} queries)")
    assert recall_at_5 >= 0.95
    assert mrr >= 0.90


def test_build_bm25_index_writes_a_loadable_file(tmp_path):
    path = tmp_path / "bm25.json"
    count = build_bm25_index(load_documents(), path)
    assert count == 519
    assert len(BM25Index.load(path)) == 519
