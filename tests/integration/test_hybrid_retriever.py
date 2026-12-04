"""Hybrid search on the REAL knowledge base.

The offline tests use a fake embedder, so they prove the wiring and the fallback, not quality.
The live test (needs the real index) compares dense, BM25 and hybrid on the golden set and prints
the numbers; the full, careful comparison is milestone M7.
"""

import json
import statistics
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.rag.bm25 import BM25Index
from app.rag.chunking import chunk_documents
from app.rag.embedder import EmbeddingError
from app.rag.hybrid import HybridRetriever, open_hybrid_retriever
from app.rag.ingest import build_dense_index, load_documents
from app.rag.retriever import (
    BM25Retriever,
    DenseRetriever,
    open_bm25_retriever,
    open_dense_retriever,
)
from app.rag.vector_store import ChromaStore, IndexMismatchError, IndexNotBuiltError
from smartdesk_fakes import HashingEmbedder

pytestmark = pytest.mark.integration

GOLDEN = Path(__file__).resolve().parents[2] / "kb" / "eval" / "golden_set.jsonl"


class DownEmbedder(HashingEmbedder):
    """An embedder whose service is down."""

    def embed_query(self, text):
        raise EmbeddingError("simulated outage")


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    docs = load_documents()
    embedder = HashingEmbedder()
    store = ChromaStore(
        tmp_path_factory.mktemp("chroma"),
        collection="hybrid_kb",
        embedding_model=embedder.model_name,
    )
    build_dense_index(docs, embedder, store)
    return store, embedder, BM25Index(chunk_documents(docs))


def test_offline_hybrid_finds_an_exact_term_and_fills_every_score(parts):
    store, embedder, index = parts
    hybrid = HybridRetriever(DenseRetriever(store, embedder), BM25Retriever(index))
    outcome = hybrid.search_detailed("UDP port 51820", k=5)
    assert "IT-03" in [r.chunk.doc_id for r in outcome.chunks[:3]]
    top = outcome.chunks[0]
    assert top.rrf_score and top.dense_score is not None and top.bm25_score
    assert outcome.degraded is False


def test_offline_hybrid_survives_an_embedding_outage_on_the_real_kb(parts):
    store, _, index = parts
    hybrid = HybridRetriever(DenseRetriever(store, DownEmbedder()), BM25Retriever(index))
    outcome = hybrid.search_detailed("Rs 500 receipt", k=3)
    assert outcome.degraded is True
    assert outcome.chunks[0].chunk.doc_id == "HR-04"  # keyword search alone still answers it


def test_domain_filter_works_through_the_whole_hybrid_path(parts):
    store, embedder, index = parts
    hybrid = HybridRetriever(DenseRetriever(store, embedder), BM25Retriever(index))
    for domain in ("IT", "HR", "Onboarding", "Payroll"):
        results = hybrid.search("how many days", k=10, domain=domain)
        assert results and {r.chunk.domain for r in results} == {domain}


# --- live: real OpenAI index ------------------------------------------------------------------


@pytest.fixture(scope="module")
def live():
    settings = get_settings()
    if not settings.openai_api_key.get_secret_value():
        pytest.skip("OPENAI_API_KEY is not set")
    try:
        retrievers = (
            open_dense_retriever(settings),
            open_bm25_retriever(settings),
            open_hybrid_retriever(settings),
        )
        retrievers[0].search("test")
    except (IndexNotBuiltError, IndexMismatchError) as error:
        pytest.skip(f"index not ready: {error}")
    return retrievers


@pytest.mark.live
def test_real_indexes_describe_the_same_chunks(live):
    """open_hybrid_retriever already raises if they differ, so reaching here means they match."""
    assert live[2] is not None


@pytest.mark.live
def test_hybrid_versus_dense_versus_bm25_on_the_golden_set(live):
    dense, keyword, hybrid = live
    rows = [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    answerable = [r for r in rows if r["route"] == "rag_answer"]

    def measure(searcher):
        reciprocal, hits1, hits5 = [], 0, 0
        for row in answerable:
            found = [r.chunk.doc_id in row["docs"] for r in searcher.search(row["query"], k=10)]
            first = next((i for i, hit in enumerate(found, 1) if hit), None)
            reciprocal.append(1 / first if first else 0.0)
            hits1 += first == 1
            hits5 += bool(first and first <= 5)
        n = len(answerable)
        return hits1 / n, hits5 / n, statistics.mean(reciprocal)

    results = {"dense": measure(dense), "bm25": measure(keyword), "hybrid": measure(hybrid)}
    print(
        f"\n{'':8} {'Recall@1':>9} {'Recall@5':>9} {'MRR':>7}   ({len(answerable)} answerable queries)"
    )
    for name, (r1, r5, mrr) in results.items():
        print(f"{name:8} {r1:9.3f} {r5:9.3f} {mrr:7.3f}")

    # Guards against a broken fusion, not a claim of superiority (that is what M7 measures).
    assert results["hybrid"][1] >= 0.97
    assert results["hybrid"][2] >= 0.90
