"""The whole M3 chain on the REAL knowledge base, with a fake embedder (no network, no cost).

This proves the wiring: load -> chunk -> embed -> store in Chroma -> query -> RetrievedChunk.
It does NOT prove retrieval quality, because the fake embedder only matches shared words.
Quality with real OpenAI embeddings is measured by test_dense_live.py and the M7 evaluation.
"""

import pytest

from app.rag.ingest import build_dense_index, load_documents
from app.rag.retriever import DenseRetriever
from app.rag.vector_store import ChromaStore
from smartdesk_fakes import HashingEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def retriever_and_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    embedder = HashingEmbedder()
    store = ChromaStore(path, collection="kb_test", embedding_model=embedder.model_name)
    report = build_dense_index(load_documents(), embedder, store)
    return DenseRetriever(store, embedder), report


def test_the_report_counts_files_and_chunks(retriever_and_report):
    _, report = retriever_and_report
    assert report.documents == 35
    assert report.chunks == 519
    assert report.dimension == HashingEmbedder.DIM


def test_a_password_question_finds_the_password_document(retriever_and_report):
    retriever, _ = retriever_and_report
    results = retriever.search("how do I reset my password", k=3)
    assert "IT-01" in [r.chunk.doc_id for r in results]


def test_results_carry_a_dense_score_and_no_other_scores_yet(retriever_and_report):
    retriever, _ = retriever_and_report
    results = retriever.search("vpn connection timed out", k=5)
    assert len(results) == 5
    scores = [r.dense_score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(r.bm25_score is None and r.rerank_score is None for r in results)


def test_the_domain_filter_works_on_the_real_kb(retriever_and_report):
    retriever, _ = retriever_and_report
    for domain in ("IT", "HR", "Onboarding", "Payroll"):
        results = retriever.search("how many days", k=10, domain=domain)
        assert results and {r.chunk.domain for r in results} == {domain}


def test_an_empty_query_is_rejected(retriever_and_report):
    retriever, _ = retriever_and_report
    with pytest.raises(ValueError):
        retriever.search("   ")
