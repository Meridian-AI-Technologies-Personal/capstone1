"""Choose the escalation thresholds from labelled scores, and measure them honestly (M9).

The two mistakes do not cost the same. Answering a question the KB cannot answer risks a made-up
answer; escalating an answerable one only creates an unnecessary ticket offer. So:

  HIGH thresholds (ANSWER zone): each signal must be above the highest value any unanswerable
      calibration question reached, plus a safety margin, because thresholds that just clear the
      worst example seen will not clear the next one. Fewer questions get a direct ANSWER; the rest
      are checked by the LLM, which reads the chunks anyway in order to answer.
  LOW thresholds (ESCALATE zone): at most `max_false_escalation` of answerable questions may be
      escalated outright. Among those pairs, escalate the most unanswerable ones.

Performance is reported by two-fold cross-validation: thresholds chosen on one half are scored on the
other. Paraphrases of the same question are kept in the same half, so a half is never tested on a
near-copy of something it was tuned on.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.rag.confidence import Signals, Thresholds, Verdict, decide

RERANK_MARGIN = 0.5
DENSE_MARGIN = 0.02
MAX_FALSE_ESCALATION = 0.02
SIMILAR_ENOUGH = 0.75


@dataclass(frozen=True)
class Sample:
    query: str
    answerable: bool
    signals: Signals
    topic: str = ""  # samples with the same non-empty topic stay in the same fold


def _candidates(values: Sequence[float]) -> list[float]:
    """Thresholds worth trying: below everything, between neighbours, above everything."""
    ordered = sorted(set(values))
    middles = [(a + b) / 2 for a, b in zip(ordered, ordered[1:])]
    return [ordered[0] - 1e-3, *middles, ordered[-1] + 1e-3]


def calibrate(
    samples: Sequence[Sample],
    max_false_escalation: float = MAX_FALSE_ESCALATION,
    rerank_margin: float = RERANK_MARGIN,
    dense_margin: float = DENSE_MARGIN,
) -> Thresholds:
    if any(s.signals.rerank is None or s.signals.dense is None for s in samples):
        raise ValueError(
            "calibration needs both signals for every sample (run it with all services up)"
        )
    pos = [(s.signals.rerank, s.signals.dense) for s in samples if s.answerable]
    neg = [(s.signals.rerank, s.signals.dense) for s in samples if not s.answerable]
    if not pos or not neg:
        raise ValueError("calibration needs both answerable and unanswerable samples")

    reranks = _candidates([r for r, _ in pos + neg])
    denses = _candidates([d for _, d in pos + neg])

    # ANSWER zone: each signal must beat EVERY unanswerable sample, by a margin. A looser rule that
    # only excluded them jointly answered 16% of unseen unanswerable questions in cross-validation.
    rerank_high = max(r for r, _ in neg) + rerank_margin
    dense_high = max(d for _, d in neg) + dense_margin

    # ESCALATE zone: lose at most the allowed share of answerable samples, catch the most others.
    # Ties go to the lower (more forgiving) thresholds.
    allowed = int(max_false_escalation * len(pos))
    best_low = None
    # A low threshold may sit anywhere up to its high one, including exactly on it.
    rerank_lows = [*(v for v in reranks if v < rerank_high), rerank_high]
    dense_lows = [*(v for v in denses if v < dense_high), dense_high]
    for rl in rerank_lows:
        pos_under = sorted(d for r, d in pos if r < rl)
        neg_under = [d for r, d in neg if r < rl]
        for dl in dense_lows:
            if sum(1 for d in pos_under if d < dl) > allowed:
                break  # raising dl only escalates more answerable samples
            caught = sum(1 for d in neg_under if d < dl)
            key = (caught, -rl, -dl)
            if best_low is None or key > best_low:
                best_low = key
    _, neg_rl, neg_dl = best_low
    return Thresholds(
        rerank_low=-neg_rl, rerank_high=rerank_high, dense_low=-neg_dl, dense_high=dense_high
    )


# ------------------------------------------------------------------------------------ splitting


def _normalise(query: str) -> str:
    text = query.casefold().replace("meridian", "the company").replace("won't", "will not")
    return re.sub(r"[^a-z0-9 ]", "", text).strip()


def group_similar(samples: Sequence[Sample], threshold: float = SIMILAR_ENOUGH) -> list[list[int]]:
    """Groups of sample indexes that must stay together: same topic, or nearly the same wording."""
    parent = list(range(len(samples)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    texts = [_normalise(s.query) for s in samples]
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            same_topic = samples[i].topic and samples[i].topic == samples[j].topic
            if same_topic or SequenceMatcher(None, texts[i], texts[j]).ratio() >= threshold:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(samples)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def two_folds(samples: Sequence[Sample]) -> tuple[list[Sample], list[Sample]]:
    """Deterministic split that keeps groups whole and balances each class across the halves."""
    folds: tuple[list[Sample], list[Sample]] = ([], [])
    groups = group_similar(samples)
    # Largest groups first, then a stable pseudo-random order, each placed in the emptier half.
    groups.sort(
        key=lambda g: (-len(g), hashlib.sha1(samples[g[0]].query.encode("utf-8")).hexdigest())
    )
    counts = [{True: 0, False: 0}, {True: 0, False: 0}]
    for group in groups:
        answerable = sum(samples[i].answerable for i in group) * 2 >= len(group)
        target = 0 if counts[0][answerable] <= counts[1][answerable] else 1
        for i in group:
            folds[target].append(samples[i])
            counts[target][samples[i].answerable] += 1
    return folds


# ------------------------------------------------------------------------------------ measuring


@dataclass(frozen=True)
class Outcome:
    sample: Sample
    verdict: Verdict


def score(samples: Sequence[Sample], thresholds: Thresholds) -> list[Outcome]:
    return [Outcome(s, decide(s.signals, thresholds).verdict) for s in samples]


def cross_validate(samples: Sequence[Sample]) -> tuple[list[Outcome], list[Thresholds]]:
    """Every sample is judged by thresholds chosen without it."""
    first, second = two_folds(samples)
    outcomes: list[Outcome] = []
    chosen: list[Thresholds] = []
    for train, test in ((first, second), (second, first)):
        thresholds = calibrate(train)
        chosen.append(thresholds)
        outcomes.extend(score(test, thresholds))
    return outcomes, chosen


def counts(outcomes: Sequence[Outcome], answerable: bool) -> dict[Verdict, int]:
    return {
        v: sum(1 for o in outcomes if o.sample.answerable == answerable and o.verdict == v)
        for v in Verdict
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; stays sensible for small samples and for 0 successes."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
