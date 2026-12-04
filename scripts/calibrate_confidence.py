"""M9: choose the escalation thresholds and report how well they work on unseen questions.

Usage:  python scripts/calibrate_confidence.py             score every question (needs indexes + API), then report
        python scripts/calibrate_confidence.py --offline   reuse the saved scores, no network and no model

Answerable questions: golden "rag_answer" rows and the retrieval benchmark.
Unanswerable questions: kb/gaps.yaml samples and golden "escalate" and "out_of_scope" rows.
Writes docs/eval/confidence.md and docs/eval/confidence-scores.json. It does NOT change the
thresholds the application uses: those are the defaults in app/core/config.py (or .env).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.rag.calibration import (  # noqa: E402
    MAX_FALSE_ESCALATION,
    Sample,
    calibrate,
    counts,
    cross_validate,
    score,
    wilson_interval,
)
from app.rag.confidence import CALIBRATED_K, Signals, Thresholds, Verdict, signals_from  # noqa: E402
from app.rag.embedder import EmbeddingError  # noqa: E402
from app.rag.reranker import RerankerError, open_reranking_retriever  # noqa: E402
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError  # noqa: E402

EVAL = ROOT / "kb" / "eval"
SCORES = ROOT / "docs" / "eval" / "confidence-scores.json"
REPORT = ROOT / "docs" / "eval" / "confidence.md"


def load_questions() -> list[tuple[str, bool, str]]:
    """(query, answerable, topic) from the existing labelled files, without exact duplicates."""

    def jsonl(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    questions: dict[str, tuple[str, bool, str]] = {}

    def add(query: str, answerable: bool, topic: str = "") -> None:
        key = query.strip().casefold()
        if key in questions and questions[key][1] != answerable:
            raise ValueError(f"'{query}' is labelled both answerable and unanswerable")
        questions.setdefault(key, (query.strip(), answerable, topic))

    for gap in yaml.safe_load((ROOT / "kb" / "gaps.yaml").read_text(encoding="utf-8"))["gaps"]:
        for query in gap["sample_queries"]:
            add(query, False, gap["id"])
    for row in jsonl(EVAL / "golden_set.jsonl"):
        if row["route"] == "rag_answer":
            add(row["query"], True)
        elif row["route"] == "escalate" or row["type"] == "out_of_scope":
            add(row["query"], False)
    for row in jsonl(EVAL / "retrieval_set.jsonl"):
        add(row["query"], True)
    return list(questions.values())


def collect() -> list[Sample]:
    retriever = open_reranking_retriever()
    print("Loading the reranker model ...")
    retriever.warm_up()
    samples = []
    questions = load_questions()
    print(f"Scoring {len(questions)} questions ...")
    for query, answerable, topic in questions:
        outcome = retriever.search_detailed(query, k=CALIBRATED_K)
        if outcome.degraded:
            raise ValueError(
                f"retrieval ran degraded, so the scores would be wrong: {outcome.reason}"
            )
        samples.append(Sample(query, answerable, signals_from(outcome.chunks), topic))
    return samples


def save_scores(samples: list[Sample]) -> None:
    rows = [
        {
            "query": s.query,
            "answerable": s.answerable,
            "topic": s.topic,
            "rerank": round(s.signals.rerank, 4),
            "dense": round(s.signals.dense, 4),
        }
        for s in samples
    ]
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    SCORES.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def load_scores() -> list[Sample]:
    if not SCORES.exists():
        raise ValueError(f"no saved scores at {SCORES}; run once without --offline")
    return [
        Sample(r["query"], r["answerable"], Signals(r["rerank"], r["dense"]), r["topic"])
        for r in json.loads(SCORES.read_text(encoding="utf-8"))
    ]


def fmt(t: Thresholds) -> str:
    return (
        f"rerank low {t.rerank_low:+.2f} / high {t.rerank_high:+.2f}, "
        f"similarity low {t.dense_low:.3f} / high {t.dense_high:.3f}"
    )


def table(outcomes) -> list[str]:
    lines = [
        "| Question type | n | Answer | Check (LLM decides) | Escalate |",
        "|---|---|---|---|---|",
    ]
    for label, answerable in (("Answerable", True), ("Unanswerable", False)):
        c = counts(outcomes, answerable)
        n = sum(c.values())
        cells = " | ".join(
            f"{c[v]} ({c[v] / n:.0%})" for v in (Verdict.ANSWER, Verdict.CHECK, Verdict.ESCALATE)
        )
        lines.append(f"| {label} | {n} | {cells} |")
    return lines


def interval_line(label: str, hits: int, total: int) -> str:
    low, high = wilson_interval(hits, total)
    return f"- **{label}:** {hits} of {total} ({hits / total:.1%}; 95% interval {low:.1%} to {high:.1%})"


def report(samples: list[Sample], current: Thresholds) -> str:
    held_out, fold_thresholds = cross_validate(samples)
    final = calibrate(samples)
    pos, neg = counts(held_out, True), counts(held_out, False)
    n_pos, n_neg = sum(pos.values()), sum(neg.values())

    lines = [
        "# Escalation gate calibration (M9)",
        "",
        f"{n_pos} answerable and {n_neg} unanswerable questions, each scored on the top {CALIBRATED_K} chunks.",
        "",
        "## Performance on questions the thresholds did not see (two-fold cross-validation)",
        "",
        *table(held_out),
        "",
        interval_line(
            "Unanswerable questions answered directly (the dangerous error)",
            neg[Verdict.ANSWER],
            n_neg,
        ),
        interval_line(
            "Answerable questions escalated outright (unnecessary ticket offer)",
            pos[Verdict.ESCALATE],
            n_pos,
        ),
        interval_line(
            "Unanswerable questions escalated without needing the LLM", neg[Verdict.ESCALATE], n_neg
        ),
        interval_line(
            "Answerable questions answered without needing the LLM check",
            pos[Verdict.ANSWER],
            n_pos,
        ),
        "",
        f"Calibration rules: a direct answer needs both signals above every unanswerable training question; at most "
        f"{MAX_FALSE_ESCALATION:.0%} of answerable training questions may be escalated outright.",
        "",
        "Thresholds chosen in each fold (how stable they are):",
        "",
        *[f"- Fold {i}: {fmt(t)}" for i, t in enumerate(fold_thresholds, 1)],
        "",
    ]
    wrong = [
        o
        for o in held_out
        if (not o.sample.answerable and o.verdict == Verdict.ANSWER)
        or (o.sample.answerable and o.verdict == Verdict.ESCALATE)
    ]
    lines += ["## Held-out mistakes", ""]
    lines += (
        ["None."]
        if not wrong
        else [
            f"- {'answered an unanswerable' if not o.sample.answerable else 'escalated an answerable'} question: "
            f'"{o.sample.query}" (rerank {o.sample.signals.rerank:+.2f}, similarity {o.sample.signals.dense:.3f})'
            for o in wrong
        ]
    )
    lines += [
        "",
        "## Thresholds chosen on all the data",
        "",
        f"- {fmt(final)}",
        "",
        "## The thresholds the application is using now, on all the data",
        "",
        f"{fmt(current)}",
        "",
        *table(score(samples, current)),
        "",
        "This last table includes the data the thresholds were chosen from, so it flatters them. "
        "Quote the cross-validation table.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="reuse saved scores")
    args = parser.parse_args()
    try:
        if args.offline:
            samples = load_scores()
        else:
            samples = collect()
            save_scores(samples)
        current = get_settings().confidence_thresholds
        text = report(samples, current)
        final = calibrate(samples)
    except (
        EmbeddingError,
        RerankerError,
        IndexNotBuiltError,
        IndexMismatchError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        return 2
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {REPORT}")
    print("To adopt the new thresholds, set these in app/core/config.py (or .env):")
    print(
        f"  CONFIDENCE_RERANK_LOW={final.rerank_low:.2f}\n  CONFIDENCE_RERANK_HIGH={final.rerank_high:.2f}"
    )
    print(
        f"  CONFIDENCE_DENSE_LOW={final.dense_low:.3f}\n  CONFIDENCE_DENSE_HIGH={final.dense_high:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
