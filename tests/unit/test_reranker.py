"""Reranker tests with a fake scorer. No model download, no network."""

import pytest

from app.rag.hybrid import SearchOutcome
from app.rag.models import Chunk, RetrievedChunk
from app.rag.reranker import (
    CrossEncoderScorer,
    Reranker,
    RerankerError,
    RerankingRetriever,
)


def chunk(chunk_id: str, text: str = "") -> Chunk:
    return Chunk(
        chunk_id,
        "IT-01",
        "Policy",
        "IT",
        "t",
        "faq",
        "FAQ > Q?",
        f"display {chunk_id}",
        text or f"Policy > FAQ\n\nembed {chunk_id}",
        5,
        "synthetic",
    )


def candidate(chunk_id: str, **scores) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk(chunk_id), **scores)


class FakeScorer:
    """Scores each text by a number written into a lookup, and records what it was asked."""

    def __init__(self, by_id: dict[str, float]):
        self.by_id, self.calls = by_id, []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [self.by_id[text.rsplit(" ", 1)[-1]] for text in texts]  # texts end in the chunk id


# --- Reranker -------------------------------------------------------------------------------


def test_candidates_are_reordered_by_score_and_marked_with_it():
    scorer = FakeScorer({"a": -3.0, "b": 8.5, "c": 1.0})
    ranked = Reranker(scorer).rerank("q", [candidate("a"), candidate("b"), candidate("c")], k=3)
    assert [r.chunk.chunk_id for r in ranked] == ["b", "c", "a"]
    assert [r.rerank_score for r in ranked] == [8.5, 1.0, -3.0]


def test_earlier_scores_are_kept_alongside_the_new_one():
    original = candidate("a", dense_score=0.61, bm25_score=12.5, rrf_score=0.033)
    (ranked,) = Reranker(FakeScorer({"a": 4.2})).rerank("q", [original], k=1)
    assert (ranked.dense_score, ranked.bm25_score, ranked.rrf_score) == (0.61, 12.5, 0.033)
    assert ranked.rerank_score == 4.2
    assert original.rerank_score is None  # the input object is not modified


def test_only_the_top_k_are_returned():
    scorer = FakeScorer({str(i): float(i) for i in range(10)})
    ranked = Reranker(scorer).rerank("q", [candidate(str(i)) for i in range(10)], k=3)
    assert [r.chunk.chunk_id for r in ranked] == ["9", "8", "7"]


def test_equal_scores_keep_their_incoming_order():
    ranked = Reranker(FakeScorer({"a": 1.0, "b": 1.0, "c": 1.0})).rerank(
        "q", [candidate("b"), candidate("a"), candidate("c")], k=3
    )
    assert [r.chunk.chunk_id for r in ranked] == ["b", "a", "c"]


def test_the_scorer_sees_the_embedded_text_with_title_and_heading():
    scorer = FakeScorer({"a": 1.0})
    Reranker(scorer).rerank("  my question  ", [candidate("a")], k=1)
    query, texts = scorer.calls[0]
    assert query == "my question"  # whitespace trimmed
    assert texts == ["Policy > FAQ\n\nembed a"]


def test_no_candidates_means_no_results_and_no_scoring():
    scorer = FakeScorer({})
    assert Reranker(scorer).rerank("q", [], k=5) == []
    assert scorer.calls == []


@pytest.mark.parametrize("bad_k", [0, -2, 1.5, None])
def test_a_bad_k_is_rejected(bad_k):
    with pytest.raises(ValueError, match="positive integer"):
        Reranker(FakeScorer({"a": 1.0})).rerank("q", [candidate("a")], k=bad_k)


def test_an_empty_query_is_rejected():
    for bad in ("", "   ", None):
        with pytest.raises(ValueError, match="empty"):
            Reranker(FakeScorer({})).rerank(bad, [candidate("a")])


def test_a_scorer_that_returns_the_wrong_number_of_scores_is_an_error():
    class Short:
        def score(self, query, texts):
            return [1.0]

    with pytest.raises(RerankerError, match="scored 1 of 2"):
        Reranker(Short()).rerank("q", [candidate("a"), candidate("b")])


# --- CrossEncoderScorer (without loading any model) ---------------------------------------------


def test_creating_the_scorer_does_not_load_the_model():
    scorer = CrossEncoderScorer("this/model-does-not-exist")  # would fail if it loaded eagerly
    assert scorer.model_name == "this/model-does-not-exist"
    assert scorer.score("q", []) == []  # nothing to score, so still nothing loaded


def test_a_model_that_cannot_load_gives_a_clear_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("simulated: package missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(RerankerError, match="could not load the reranker model"):
        CrossEncoderScorer("any/model").score("q", ["text"])


# --- RerankingRetriever ---------------------------------------------------------------------


class FakeHybrid:
    def __init__(self, chunks, degraded=False, reason=None):
        self.chunks, self.degraded, self.reason, self.calls = chunks, degraded, reason, []

    def search_detailed(self, query, k=5, domain=None):
        self.calls.append({"query": query, "k": k, "domain": domain})
        return SearchOutcome(chunks=self.chunks[:k], degraded=self.degraded, reason=self.reason)


def test_it_asks_for_the_candidate_count_then_returns_only_k():
    base = FakeHybrid([candidate(str(i)) for i in range(30)])
    scorer = FakeScorer({str(i): float(i) for i in range(30)})
    outcome = RerankingRetriever(base, Reranker(scorer), candidates=20).search_detailed(
        "q", k=3, domain="HR"
    )
    assert base.calls == [{"query": "q", "k": 20, "domain": "HR"}]
    assert len(scorer.calls[0][1]) == 20  # exactly 20 candidates were scored
    assert [r.chunk.chunk_id for r in outcome.chunks] == ["19", "18", "17"]
    assert outcome.degraded is False


def test_asking_for_more_than_the_candidate_count_still_works():
    base = FakeHybrid([candidate(str(i)) for i in range(40)])
    scorer = FakeScorer({str(i): float(i) for i in range(40)})
    outcome = RerankingRetriever(base, Reranker(scorer), candidates=5).search_detailed("q", k=8)
    assert base.calls[0]["k"] == 8 and len(outcome.chunks) == 8


def test_a_failing_reranker_falls_back_to_the_hybrid_order_and_says_so():
    class Broken:
        def score(self, query, texts):
            raise RerankerError("model files missing")

    base = FakeHybrid([candidate("first"), candidate("second"), candidate("third")])
    outcome = RerankingRetriever(base, Reranker(Broken())).search_detailed("q", k=2)
    assert [r.chunk.chunk_id for r in outcome.chunks] == ["first", "second"]
    assert all(r.rerank_score is None for r in outcome.chunks)
    assert outcome.degraded is True and "reranker unavailable" in outcome.reason


def test_a_degraded_first_stage_is_reported_together_with_a_reranker_failure():
    class Broken:
        def score(self, query, texts):
            raise RerankerError("boom")

    base = FakeHybrid([candidate("a")], degraded=True, reason="vector search unavailable (down)")
    outcome = RerankingRetriever(base, Reranker(Broken())).search_detailed("q")
    assert (
        "vector search unavailable" in outcome.reason and "reranker unavailable" in outcome.reason
    )


def test_a_degraded_first_stage_alone_is_passed_through():
    base = FakeHybrid([candidate("a")], degraded=True, reason="vector search unavailable (down)")
    outcome = RerankingRetriever(base, Reranker(FakeScorer({"a": 2.0}))).search_detailed("q")
    assert outcome.degraded is True and outcome.reason == "vector search unavailable (down)"
    assert outcome.chunks[0].rerank_score == 2.0  # reranking still worked


def test_arguments_are_checked_before_any_work():
    base = FakeHybrid([candidate("a")])
    retriever = RerankingRetriever(base, Reranker(FakeScorer({"a": 1.0})))
    for call in (
        lambda: retriever.search("q", k=0),
        lambda: retriever.search("q", domain="it"),
        lambda: retriever.search(" "),
    ):
        with pytest.raises(ValueError):
            call()
    assert base.calls == []


def test_search_returns_just_the_chunks():
    base = FakeHybrid([candidate("a")])
    chunks = RerankingRetriever(base, Reranker(FakeScorer({"a": 1.0}))).search("q", k=1)
    assert [c.chunk.chunk_id for c in chunks] == ["a"]


def test_warm_up_loads_the_model_when_the_scorer_has_one_and_is_harmless_when_not():
    class Loadable:
        loaded = 0

        def warm_up(self):
            self.loaded += 1

        def score(self, query, texts):
            return [0.0] * len(texts)

    loadable = Loadable()
    Reranker(loadable).warm_up()
    assert loadable.loaded == 1
    Reranker(FakeScorer({})).warm_up()  # a scorer with nothing to load: no error
