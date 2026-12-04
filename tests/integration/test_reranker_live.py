"""The real cross-encoder model, and the full pipeline on the real index.

Needs the model files (about 90 MB, downloaded once from Hugging Face; the first load took about a
minute). The pipeline tests also need the OpenAI index built by `python -m scripts.build_kb`.
Anything that is not available is skipped, never failed.
"""

import json
import statistics
import time
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.rag.hybrid import open_hybrid_retriever
from app.rag.models import Chunk, RetrievedChunk
from app.rag.reranker import CrossEncoderScorer, Reranker, RerankerError, RerankingRetriever
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError

pytestmark = [pytest.mark.integration, pytest.mark.model]

GOLDEN = Path(__file__).resolve().parents[2] / "kb" / "eval" / "golden_set.jsonl"


def auc(positive, negative):
    """Chance that a random 'in the KB' score beats a random 'not in the KB' score (1.0 = perfect)."""
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (
        len(positive) * len(negative)
    )


@pytest.fixture(scope="module")
def scorer():
    model = CrossEncoderScorer(get_settings().reranker_model)
    try:
        model.warm_up()
    except RerankerError as error:
        pytest.skip(f"reranker model not available: {error}")
    return model


def test_the_real_model_ranks_a_relevant_text_above_irrelevant_ones(scorer):
    scores = scorer.score(
        "how do I reset my password",
        [
            "Go to the self-service portal, click Forgot Password and follow the steps.",
            "Casual leave is twelve days a year.",
            "Payday is the last working day of the month.",
        ],
    )
    assert scores[0] > scores[1] and scores[0] > scores[2]
    assert scores[0] - max(scores[1:]) > 3  # a wide margin, not a coin flip


def test_scores_are_deterministic(scorer):
    pair = ("vpn timed out", ["Switch to TCP fallback if the router blocks UDP."])
    assert scorer.score(*pair) == scorer.score(*pair)


def test_reranking_twenty_candidates_is_fast_enough(scorer):
    texts = ["Some policy text about leave, payroll and the VPN client. " * 6] * 20
    scorer.score("warm up", texts)  # first call includes one-off setup
    started = time.perf_counter()
    scorer.score("how many sick leaves", texts)
    assert time.perf_counter() - started < 2.0  # measured at about 0.1 s on a CPU


def test_an_unknown_model_name_gives_a_clear_error():
    with pytest.raises(RerankerError, match="could not load the reranker model"):
        CrossEncoderScorer("no-such-org/no-such-model-xyz").score("q", ["text"])


def test_reranker_on_hand_made_candidates(scorer):
    def make(chunk_id, text):
        return RetrievedChunk(
            Chunk(
                chunk_id,
                "X-01",
                "Policy",
                "HR",
                "t",
                "faq",
                "FAQ > Q?",
                text,
                f"Policy > FAQ\n\n{text}",
                9,
                "s",
            )
        )

    ranked = Reranker(scorer).rerank(
        "how many sick leaves do I get",
        [
            make("leave", "Casual leave is twelve days a year."),
            make("sick", "Sick leave is eight days a year."),
            make("pay", "Payday is the last working day."),
        ],
        k=3,
    )
    assert ranked[0].chunk.chunk_id == "sick"
    assert all(r.rerank_score is not None for r in ranked)


# --- the full pipeline on the real index ------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline(scorer):
    settings = get_settings()
    if not settings.openai_api_key.get_secret_value():
        pytest.skip("OPENAI_API_KEY is not set")
    try:
        retriever = RerankingRetriever(
            open_hybrid_retriever(settings), Reranker(scorer), settings.rerank_candidates
        )
        retriever.search("test")
    except (IndexNotBuiltError, IndexMismatchError) as error:
        pytest.skip(f"index not ready: {error}")
    return retriever


@pytest.mark.live
def test_the_pipeline_returns_all_four_scores(pipeline):
    outcome = pipeline.search_detailed("How do I reset my password?", k=3)
    assert outcome.degraded is False
    top = outcome.chunks[0]
    assert top.chunk.doc_id == "IT-01"
    assert None not in (top.dense_score, top.bm25_score, top.rrf_score, top.rerank_score)
    assert [r.rerank_score for r in outcome.chunks] == sorted(
        (r.rerank_score for r in outcome.chunks), reverse=True
    )


@pytest.mark.live
def test_the_rerank_score_separates_questions_the_kb_can_answer_from_gaps(pipeline):
    """The reason this stage exists for SmartDesk: a confidence signal for 'escalate to a ticket'.

    Measured when written: median top-1 score +8.0 for answerable and -6.4 for gap queries,
    AUC 0.986. The assertions leave margin. The exact threshold is chosen later, on this data.
    """
    rows = [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    answerable = [
        pipeline.search(r["query"], k=1)[0].rerank_score for r in rows if r["route"] == "rag_answer"
    ]
    gaps = [
        pipeline.search(r["query"], k=1)[0].rerank_score for r in rows if r["route"] == "escalate"
    ]
    separation = auc(answerable, gaps)
    print(
        f"\nrerank top-1 score  answerable: median {statistics.median(answerable):.2f} (min {min(answerable):.2f})"
        f"   gap: median {statistics.median(gaps):.2f} (max {max(gaps):.2f})   AUC {separation:.3f}"
    )
    assert statistics.median(answerable) - statistics.median(gaps) > 8
    assert separation >= 0.95
