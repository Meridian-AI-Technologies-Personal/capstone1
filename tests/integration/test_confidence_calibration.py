"""Regression guard: the configured thresholds against the saved real scores (no network, no model).

If someone edits the thresholds by hand, or recalibrates and forgets to check, these fail.
"""

import pytest

from app.core.config import Settings
from app.rag.calibration import counts, score
from app.rag.confidence import Verdict
from scripts.calibrate_confidence import SCORES, load_questions, load_scores

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def samples():
    if not SCORES.exists():
        pytest.skip("no saved scores: run scripts/calibrate_confidence.py")
    return load_scores()


@pytest.fixture(scope="module")
def defaults():
    return Settings(_env_file=None).confidence_thresholds


def test_the_saved_scores_cover_the_current_questions(samples):
    saved = {(s.query, s.answerable) for s in samples}
    current = {(query, answerable) for query, answerable, _ in load_questions()}
    assert saved == current, "the question files changed: rerun scripts/calibrate_confidence.py"


def test_default_thresholds_answer_no_known_unanswerable_question(samples, defaults):
    assert counts(score(samples, defaults), answerable=False)[Verdict.ANSWER] == 0


def test_default_thresholds_rarely_escalate_an_answerable_question(samples, defaults):
    c = counts(score(samples, defaults), answerable=True)
    assert c[Verdict.ESCALATE] / sum(c.values()) <= 0.03


def test_default_thresholds_still_decide_a_useful_share_without_the_llm(samples, defaults):
    pos = counts(score(samples, defaults), answerable=True)
    neg = counts(score(samples, defaults), answerable=False)
    assert pos[Verdict.ANSWER] / sum(pos.values()) >= 0.15
    assert neg[Verdict.ESCALATE] / sum(neg.values()) >= 0.40
