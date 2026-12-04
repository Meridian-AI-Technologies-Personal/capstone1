"""The faithfulness arithmetic, with a stubbed judge."""

import pytest

from app.llm.port import LLMReply
from app.rag.faithfulness import Judgement, judge, summarize


def judging(data):
    class Model:
        def complete_json(self, system, user, *args):
            self.user = user
            return LLMReply(data, "judge")

    return Model()


def test_only_an_explicit_true_counts_as_supported():
    data = {
        "claims": [
            {"claim": "a", "supported": True},
            {"claim": "b", "supported": False},
            {"claim": "c", "supported": "yes"},
            {"claim": "d"},
        ],
        "relevant": True,
    }
    verdict = judge(judging(data), "q", "answer", ["source text"])
    assert verdict.claims == 4 and verdict.unsupported == ("b", "c", "d")
    assert verdict.faithfulness == 0.25 and verdict.relevant


def test_the_judge_sees_the_question_answer_and_cited_sources():
    model = judging({"claims": [], "relevant": False})
    verdict = judge(model, "the question", "the answer", ["first source", "second source"])
    for text in ("the question", "the answer", "first source", "second source"):
        assert text in model.user
    assert verdict.faithfulness is None


def test_summary_averages_over_answers_and_skips_those_without_claims():
    summary = summarize(
        [Judgement(4, ("x",), True), Judgement(1, (), False), Judgement(0, (), True)]
    )
    assert summary.answers == 2 and summary.mean_faithfulness == pytest.approx(0.875)
    assert summary.claim_support == pytest.approx(0.8)
    assert summary.fully_supported == 1 and summary.relevant == 1


def test_nothing_to_score_is_an_error_not_a_perfect_result():
    with pytest.raises(ValueError):
        summarize([Judgement(0, (), True)])
