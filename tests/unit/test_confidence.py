"""The escalation gate and its calibration, on hand-made scores. No network, no models."""

import hashlib

import pytest

from app.core.config import Settings
from app.rag.calibration import (
    Sample,
    calibrate,
    counts,
    cross_validate,
    group_similar,
    score,
    two_folds,
    wilson_interval,
)
from app.rag.confidence import (
    Resolution,
    Signals,
    Thresholds,
    Verdict,
    assess,
    decide,
    resolve,
    signals_from,
)
from app.rag.models import Chunk, RetrievedChunk

T = Thresholds(rerank_low=-4.0, rerank_high=4.0, dense_low=0.40, dense_high=0.70)


def hit(rerank=None, dense=None) -> RetrievedChunk:
    chunk = Chunk("c", "IT-01", "T", "IT", "t", "faq", "s", "d", "e", 1, "synthetic")
    return RetrievedChunk(chunk=chunk, rerank_score=rerank, dense_score=dense)


# ------------------------------------------------------------------------------------ verdicts


@pytest.mark.parametrize(
    "rerank, dense, expected",
    [
        (8.0, 0.80, Verdict.ANSWER),
        (4.0, 0.70, Verdict.ANSWER),  # exactly on the high thresholds counts as strong
        (8.0, 0.50, Verdict.CHECK),  # one strong signal is not enough
        (0.0, 0.80, Verdict.CHECK),
        (0.0, 0.50, Verdict.CHECK),
        (-9.0, 0.60, Verdict.CHECK),  # one weak signal alone does not escalate
        (-9.0, 0.30, Verdict.ESCALATE),
        (-4.0, 0.30, Verdict.CHECK),  # exactly on a low threshold is not "weak"
    ],
)
def test_two_signals_give_the_expected_verdict(rerank, dense, expected):
    assert decide(Signals(rerank, dense), T).verdict == expected


@pytest.mark.parametrize("signals", [Signals(99.0, None), Signals(None, 0.99)])
def test_a_missing_signal_can_never_produce_a_direct_answer(signals):
    assert decide(signals, T).verdict == Verdict.CHECK


@pytest.mark.parametrize("signals", [Signals(-9.0, None), Signals(None, 0.10), Signals(None, None)])
def test_a_single_weak_signal_or_no_signal_escalates(signals):
    assert decide(signals, T).verdict == Verdict.ESCALATE


def test_nothing_retrieved_escalates():
    result = assess([], T)
    assert result.verdict == Verdict.ESCALATE and "nothing" in result.reason


def test_signals_are_the_best_score_across_chunks_ignoring_missing_ones():
    signals = signals_from([hit(1.0, None), hit(6.0, 0.55), hit(None, 0.75)])
    assert signals == Signals(rerank=6.0, dense=0.75)
    assert signals_from([hit()]) == Signals(None, None)


def test_the_reason_names_the_scores():
    assert "rerank 8.00" in decide(Signals(8.0, 0.8), T).reason


def test_thresholds_with_low_above_high_are_rejected():
    with pytest.raises(ValueError, match="rerank_low"):
        Thresholds(5.0, 4.0, 0.4, 0.7)
    with pytest.raises(ValueError, match="dense_low"):
        Thresholds(-4.0, 4.0, 0.8, 0.7)


def test_settings_validate_thresholds_and_treat_blank_as_default(tmp_path):
    with pytest.raises(ValueError, match="rerank_low"):
        Settings(_env_file=None, confidence_rerank_low=10.0)
    blank = Settings(_env_file=None, confidence_dense_high="")
    assert blank.confidence_dense_high == Settings.model_fields["confidence_dense_high"].default


# ------------------------------------------------------------------- unsure means a ticket

STRONG, MIDDLE, WEAK = Signals(8.0, 0.8), Signals(0.0, 0.5), Signals(-9.0, 0.2)


@pytest.mark.parametrize("signals", [STRONG, MIDDLE])
def test_a_confirmed_answer_is_given_when_retrieval_is_not_weak(signals):
    assert resolve(decide(signals, T), grounded=True) == Resolution.ANSWER


@pytest.mark.parametrize("signals", [STRONG, MIDDLE, WEAK])
@pytest.mark.parametrize("grounded", [False, None, "yes", "unsure", 1])
def test_anything_short_of_a_real_confirmation_becomes_a_ticket(signals, grounded):
    assert resolve(decide(signals, T), grounded=grounded) == Resolution.TICKET


def test_weak_retrieval_becomes_a_ticket_even_if_the_model_claims_it_is_answered():
    assert resolve(decide(WEAK, T), grounded=True) == Resolution.TICKET


# --------------------------------------------------------------------------------- calibration


def sample(query, answerable, rerank, dense, topic="") -> Sample:
    return Sample(query, answerable, Signals(rerank, dense), topic)


def synthetic():
    def words(i):  # distinct wording, so the splitter does not treat them as paraphrases
        return hashlib.sha256(str(i).encode()).hexdigest()[:24]

    good = [sample(f"a {words(i)}", True, 5.0 + i * 0.1, 0.70 + i * 0.002) for i in range(60)]
    bad = [
        sample(f"g {words(1000 + i)}", False, -9.0 + i * 0.2, 0.20 + i * 0.01) for i in range(20)
    ]
    return good + bad


def test_calibration_never_lets_a_training_gap_be_answered():
    samples = synthetic() + [sample("a near miss gap", False, 6.0, 0.72)]
    thresholds = calibrate(samples)
    assert counts(score(samples, thresholds), answerable=False)[Verdict.ANSWER] == 0
    assert thresholds.rerank_high > 6.0 and thresholds.dense_high > 0.72


def test_calibration_respects_the_false_escalation_limit():
    # five answerable questions look exactly like gaps: only 2% of answerable may be escalated
    odd = [sample(f"odd answerable {i}", True, -9.5, 0.15) for i in range(5)]
    samples = synthetic() + odd
    thresholds = calibrate(samples)
    escalated = counts(score(samples, thresholds), answerable=True)[Verdict.ESCALATE]
    assert escalated <= int(0.02 * 65)


def test_calibration_escalates_clear_gaps():
    thresholds = calibrate(synthetic())
    assert counts(score(synthetic(), thresholds), answerable=False)[Verdict.ESCALATE] == 20


def test_calibration_needs_both_classes_and_both_signals():
    with pytest.raises(ValueError, match="both answerable"):
        calibrate([sample("q", True, 1.0, 0.5)])
    with pytest.raises(ValueError, match="both signals"):
        calibrate([sample("q", True, None, 0.5), sample("r", False, 1.0, 0.5)])


# ----------------------------------------------------------------------------------- splitting


def test_same_topic_and_near_identical_wording_stay_together():
    samples = [
        sample("My monitor is flickering", False, 0, 0, topic="GAP-01"),
        sample("Black lines on the display", False, 0, 0, topic="GAP-01"),
        sample("Does Meridian give personal loans?", False, 0, 0),
        sample("Does the company give personal loans?", False, 0, 0),
        sample("Who won the cricket match?", False, 0, 0),
    ]
    groups = sorted(sorted(g) for g in group_similar(samples))
    assert groups == [[0, 1], [2, 3], [4]]


def test_folds_are_disjoint_complete_balanced_and_deterministic():
    samples = synthetic()
    first, second = two_folds(samples)
    assert sorted(s.query for s in first + second) == sorted(s.query for s in samples)
    assert not {s.query for s in first} & {s.query for s in second}
    for answerable in (True, False):
        a = sum(s.answerable == answerable for s in first)
        b = sum(s.answerable == answerable for s in second)
        assert abs(a - b) <= max(len(g) for g in group_similar(samples))
    assert two_folds(samples) == (first, second)


def test_cross_validation_judges_every_sample_exactly_once():
    outcomes, thresholds = cross_validate(synthetic())
    assert len(outcomes) == 80 and len(thresholds) == 2
    assert len({o.sample.query for o in outcomes}) == 80


def test_wilson_interval_is_sensible_at_the_edges():
    low, high = wilson_interval(0, 31)
    assert low == 0.0 and 0.05 < high < 0.15  # zero observed errors is not proof of zero risk
    low, high = wilson_interval(31, 31)
    assert high == pytest.approx(1.0) and low > 0.85
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
