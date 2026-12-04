"""Reciprocal rank fusion and the hybrid retriever, with stub searchers. No network, no real KB."""

import pytest

from app.rag.embedder import EmbeddingError
from app.rag.hybrid import (
    HybridRetriever,
    ensure_same_chunks,
    rrf_scores,
)
from app.rag.models import Chunk, RetrievedChunk
from app.rag.vector_store import IndexMismatchError


def chunk(chunk_id: str, domain: str = "IT") -> Chunk:
    return Chunk(
        chunk_id,
        f"{domain}-01",
        "Policy",
        domain,
        "t",
        "faq",
        "FAQ > Q?",
        f"text {chunk_id}",
        f"Policy\n\ntext {chunk_id}",
        5,
        "synthetic",
    )


def dense_hit(chunk_id: str, similarity: float) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk(chunk_id), dense_score=similarity)


def bm25_hit(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk(chunk_id), bm25_score=score)


class Stub:
    """A searcher that returns prepared hits (or raises), and records how it was called."""

    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, []

    def search(self, query, k=5, domain=None):
        self.calls.append({"query": query, "k": k, "domain": domain})
        if self.error:
            raise self.error
        return self.hits[:k]


# --- reciprocal rank fusion -----------------------------------------------------------------


def test_rrf_uses_one_over_k_plus_rank():
    scores = rrf_scores([["a", "b"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)


def test_a_chunk_in_both_lists_beats_a_chunk_ranked_first_in_only_one():
    # "x" is 1st in the first list only. "y" is 2nd in both lists.
    scores = rrf_scores([["x", "y"], ["z", "y"]], k=60)
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 62)
    assert scores["y"] > scores["x"]


def test_rrf_ignores_the_size_of_the_raw_scores():
    """Only ranks matter. That is the whole point: cosine and BM25 scores are not comparable."""
    assert rrf_scores([["a", "b"], ["b", "a"]]) == rrf_scores([["a", "b"], ["b", "a"]])


def test_rrf_handles_empty_and_one_sided_input():
    assert rrf_scores([]) == {}
    assert rrf_scores([[], []]) == {}
    assert set(rrf_scores([["a"], []])) == {"a"}


def test_a_repeated_id_inside_one_list_counts_once():
    assert rrf_scores([["a", "a", "b"]])["a"] == pytest.approx(1 / 61)


def test_a_larger_k_flattens_the_gap_between_ranks():
    close = rrf_scores([["a", "b"]], k=1000)
    sharp = rrf_scores([["a", "b"]], k=1)
    assert (close["a"] - close["b"]) < (sharp["a"] - sharp["b"])


# --- hybrid retriever -----------------------------------------------------------------------


def test_results_from_both_searches_are_merged_with_all_scores():
    dense = Stub([dense_hit("a", 0.9), dense_hit("b", 0.8)])
    keyword = Stub([bm25_hit("b", 12.0), bm25_hit("c", 7.0)])
    outcome = HybridRetriever(dense, keyword).search_detailed("q", k=5)
    by_id = {r.chunk.chunk_id: r for r in outcome.chunks}
    assert set(by_id) == {"a", "b", "c"}
    assert by_id["b"].dense_score == 0.8 and by_id["b"].bm25_score == 12.0  # found by both
    assert by_id["a"].bm25_score is None and by_id["c"].dense_score is None
    assert all(r.rrf_score and r.rrf_score > 0 for r in outcome.chunks)
    assert outcome.degraded is False and outcome.reason is None


def test_a_chunk_found_by_both_searches_ranks_first():
    dense = Stub([dense_hit("only_dense", 0.95), dense_hit("both", 0.80)])
    keyword = Stub([bm25_hit("only_bm25", 20.0), bm25_hit("both", 9.0)])
    results = HybridRetriever(dense, keyword).search("q", k=3)
    assert results[0].chunk.chunk_id == "both"


def test_results_are_sorted_by_fused_score_and_limited_to_k():
    dense = Stub([dense_hit(f"d{i}", 0.9 - i / 100) for i in range(10)])
    keyword = Stub([bm25_hit(f"b{i}", 20 - i) for i in range(10)])
    results = HybridRetriever(dense, keyword).search("q", k=4)
    assert len(results) == 4
    scores = [r.rrf_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_ties_are_broken_deterministically_by_vector_rank_then_keyword_rank():
    dense = Stub([dense_hit("first", 0.9)])
    keyword = Stub([bm25_hit("second", 9.0)])
    # Both are rank 1 in exactly one list, so their fused scores tie. Vector rank wins the tie.
    ids = [r.chunk.chunk_id for r in HybridRetriever(dense, keyword).search("q")]
    assert ids == ["first", "second"]
    assert ids == [r.chunk.chunk_id for r in HybridRetriever(dense, keyword).search("q")]


def test_each_search_is_asked_for_the_candidate_count_and_the_domain():
    dense, keyword = Stub([dense_hit("a", 0.9)]), Stub([bm25_hit("a", 5.0)])
    HybridRetriever(dense, keyword, candidates=17).search("question", k=3, domain="HR")
    assert dense.calls == [{"query": "question", "k": 17, "domain": "HR"}]
    assert keyword.calls == [{"query": "question", "k": 17, "domain": "HR"}]


def test_when_keyword_search_finds_nothing_the_vector_results_still_come_back():
    outcome = HybridRetriever(Stub([dense_hit("a", 0.7)]), Stub([])).search_detailed("q")
    assert [r.chunk.chunk_id for r in outcome.chunks] == ["a"]
    assert outcome.degraded is False  # no keyword overlap is normal, not a failure


def test_both_searches_empty_gives_an_empty_result():
    outcome = HybridRetriever(Stub([]), Stub([])).search_detailed("q")
    assert outcome.chunks == [] and outcome.degraded is False


# --- graceful degradation -------------------------------------------------------------------


def test_an_embedding_outage_falls_back_to_keyword_search_and_says_so():
    dense = Stub(error=EmbeddingError("OpenAI embeddings failed after 5 attempts"))
    keyword = Stub([bm25_hit("a", 12.0), bm25_hit("b", 6.0)])
    outcome = HybridRetriever(dense, keyword).search_detailed("q", k=5)
    assert outcome.degraded is True
    assert "keyword search only" in outcome.reason and "failed after 5 attempts" in outcome.reason
    assert [r.chunk.chunk_id for r in outcome.chunks] == ["a", "b"]
    assert all(r.dense_score is None and r.bm25_score for r in outcome.chunks)
    assert all(r.rrf_score for r in outcome.chunks)


def test_a_missing_key_also_degrades_instead_of_crashing():
    dense = Stub(error=EmbeddingError("OPENAI_API_KEY is not set"))
    assert HybridRetriever(dense, Stub([bm25_hit("a", 1.0)])).search_detailed("q").degraded is True


def test_a_broken_index_is_not_hidden_by_the_fallback():
    """Degrading is for outages. A mismatched or missing index is a bug and must stay loud."""
    dense = Stub(error=IndexMismatchError("built with another model"))
    with pytest.raises(IndexMismatchError):
        HybridRetriever(dense, Stub([bm25_hit("a", 1.0)])).search("q")


def test_search_returns_just_the_chunks_even_when_degraded():
    dense = Stub(error=EmbeddingError("down"))
    results = HybridRetriever(dense, Stub([bm25_hit("a", 1.0)])).search("q")
    assert [r.chunk.chunk_id for r in results] == ["a"]


# --- argument checks (nothing is searched when the arguments are wrong) ----------------------


@pytest.mark.parametrize("bad_k", [0, -1, 2.5, "5", True, None])
def test_a_bad_k_is_rejected_before_any_search(bad_k):
    dense, keyword = Stub(), Stub()
    with pytest.raises(ValueError, match="positive integer"):
        HybridRetriever(dense, keyword).search("q", k=bad_k)
    assert dense.calls == [] and keyword.calls == []


@pytest.mark.parametrize("bad_domain", ["it", "Finance", "", "IT "])
def test_an_unknown_domain_is_rejected_before_any_search(bad_domain):
    dense, keyword = Stub(), Stub()
    with pytest.raises(ValueError, match="unknown domain"):
        HybridRetriever(dense, keyword).search("q", domain=bad_domain)
    assert dense.calls == [] and keyword.calls == []


def test_an_empty_query_is_rejected():
    for bad in ("", "   ", None):
        with pytest.raises(ValueError, match="empty"):
            HybridRetriever(Stub(), Stub()).search(bad)


# --- the two indexes must describe the same chunks --------------------------------------------


def test_matching_indexes_pass_the_consistency_check():
    ensure_same_chunks(frozenset({"a", "b"}), frozenset({"b", "a"}))


def test_different_indexes_are_refused_with_a_rebuild_hint():
    with pytest.raises(IndexMismatchError, match="Rebuild both together") as error:
        ensure_same_chunks(frozenset({"a", "b", "c"}), frozenset({"a", "b", "x", "y"}))
    assert "1 only in the vector index" in str(error.value)
    assert "2 only in BM25" in str(error.value)
