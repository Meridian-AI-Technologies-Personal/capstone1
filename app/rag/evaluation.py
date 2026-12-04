"""Retrieval evaluation (M7): chunk-level labels, rank metrics and a paired comparison.

How a case is labelled
    Each case names a document and a short fact (`contains`). A chunk is RELEVANT when it belongs to
    that document and its text contains the fact. So the label means "this chunk can answer the
    question", it does not depend on chunk ids (which change if chunking changes), and a question
    answered by both the policy chunk and its FAQ chunk accepts either one.

What is measured (per system, over the same cases)
    Hit@k   fraction of questions where a relevant chunk is in the top k   (k = 1, 3, 5)
    MRR     mean of 1 / (rank of the first relevant chunk), 0 if not in the top `depth`
    Rank 1 is the number that matters most here: the agent answers from the top few chunks.

Comparing two systems
    A difference of 0.02 on 80 questions can be luck. `paired_bootstrap` resamples the questions
    and reports a 95% interval for the MRR difference; if the interval contains 0, the data do not
    show that one system is better.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from app.rag.models import Chunk, RetrievedChunk

STYLES = ("keyword", "paraphrase", "typo", "exact", "conversational", "confusable")
DEFAULT_DEPTH = 10
HIT_KS = (1, 3, 5)

Search = Callable[[str, int], Sequence[RetrievedChunk]]


@dataclass(frozen=True)
class EvalCase:
    id: str
    query: str
    style: str
    doc_ids: tuple[str, ...]
    contains: tuple[str, ...]
    author: str = "claude"


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    rank: int | None  # 1-based rank of the first relevant chunk within `depth`, else None
    top_chunks: tuple[str, ...]  # "DOC-ID | section" of the first few results, for the miss report
    milliseconds: float

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.rank if self.rank else 0.0


@dataclass(frozen=True)
class Summary:
    cases: int
    hits: dict[int, float]  # k -> Hit@k
    mrr: float
    median_ms: float


# ----------------------------------------------------------------------------- loading and labels


def _norm(text: str) -> str:
    """Case-insensitive, whitespace-collapsed, markdown emphasis removed (so **bold** still matches)."""
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", text)).casefold().strip()


def _as_tuple(value: object) -> tuple[str, ...]:
    """Accept "x" or ["x", "y"]; return a tuple of non-blank strings."""
    items = [value] if isinstance(value, str) else list(value) if isinstance(value, list) else []
    return tuple(str(i).strip() for i in items if str(i).strip())


def load_cases(path: Path) -> list[EvalCase]:
    """Read the JSONL case file, rejecting anything malformed so a typo cannot silently skew results."""
    if not path.exists():
        raise ValueError(f"case file not found: {path}")
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} line {number}: not valid JSON ({error.msg})") from error
        missing = [f for f in ("id", "query", "style") if not str(row.get(f, "")).strip()]
        missing += [f for f in ("doc", "contains") if not _as_tuple(row.get(f))]
        if missing:
            raise ValueError(f"{path.name} line {number}: missing {', '.join(missing)}")
        if row["style"] not in STYLES:
            raise ValueError(
                f"{path.name} line {number}: style '{row['style']}' is not one of {STYLES}"
            )
        if row["id"] in seen_ids:
            raise ValueError(f"{path.name} line {number}: duplicate id {row['id']}")
        normalised = _norm(row["query"])
        if normalised in seen_queries:
            raise ValueError(f"{path.name} line {number}: duplicate query '{row['query']}'")
        seen_ids.add(row["id"])
        seen_queries.add(normalised)
        cases.append(
            EvalCase(
                id=row["id"],
                query=row["query"].strip(),
                style=row["style"],
                doc_ids=_as_tuple(row["doc"]),
                contains=_as_tuple(row["contains"]),
                author=str(row.get("author", "claude")),
            )
        )
    if not cases:
        raise ValueError(f"{path.name} has no cases")
    return cases


def relevant_chunk_ids(case: EvalCase, chunks: Sequence[Chunk]) -> frozenset[str]:
    """The chunks that can answer `case`: one of its documents, and the text contains one of its facts."""
    facts = [_norm(f) for f in case.contains]
    relevant = set()
    for chunk in chunks:
        if chunk.doc_id in case.doc_ids:
            text = _norm(chunk.text_display)
            if any(fact in text for fact in facts):
                relevant.add(chunk.chunk_id)
    return frozenset(relevant)


def label_cases(cases: Sequence[EvalCase], chunks: Sequence[Chunk]) -> dict[str, frozenset[str]]:
    """Map case id -> relevant chunk ids. Fails loudly when a label matches nothing."""
    labels = {case.id: relevant_chunk_ids(case, chunks) for case in cases}
    unlabelled = [
        f"{c.id} ({'/'.join(c.doc_ids)}: {list(c.contains)})" for c in cases if not labels[c.id]
    ]
    if unlabelled:
        raise ValueError(
            "labels that match no chunk, so the case could never be answered: "
            + "; ".join(unlabelled)
        )
    return labels


# --------------------------------------------------------------------------------------- running


def first_relevant_rank(ranked_ids: Sequence[str], relevant: frozenset[str]) -> int | None:
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant:
            return position
    return None


def evaluate(
    search: Search,
    cases: Sequence[EvalCase],
    labels: dict[str, frozenset[str]],
    depth: int = DEFAULT_DEPTH,
) -> list[CaseResult]:
    """Run `search(query, depth)` for every case and record where the first relevant chunk landed."""
    if depth < max(HIT_KS):
        raise ValueError(f"depth must be at least {max(HIT_KS)}")
    results: list[CaseResult] = []
    for case in cases:
        started = time.perf_counter()
        hits = list(search(case.query, depth))
        elapsed = (time.perf_counter() - started) * 1000
        ranked_ids = [h.chunk.chunk_id for h in hits]
        results.append(
            CaseResult(
                case_id=case.id,
                rank=first_relevant_rank(ranked_ids, labels[case.id]),
                top_chunks=tuple(
                    f"{h.chunk.doc_id} | {h.chunk.section_path.split('>')[-1].strip()[:50]}"
                    for h in hits[:3]
                ),
                milliseconds=elapsed,
            )
        )
    return results


# ------------------------------------------------------------------------------------- summaries


def summarize(results: Sequence[CaseResult]) -> Summary:
    if not results:
        raise ValueError("no results to summarise")
    n = len(results)
    hits = {k: sum(1 for r in results if r.rank is not None and r.rank <= k) / n for k in HIT_KS}
    return Summary(
        cases=n,
        hits=hits,
        mrr=sum(r.reciprocal_rank for r in results) / n,
        median_ms=statistics.median(r.milliseconds for r in results),
    )


def summarize_by(
    results: Sequence[CaseResult], cases: Sequence[EvalCase], key: Callable[[EvalCase], str]
) -> dict[str, Summary]:
    """Summaries grouped by `key(case)`, for example by query style or by author."""
    by_id = {c.id: c for c in cases}
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        groups[key(by_id[result.case_id])].append(result)
    return {name: summarize(group) for name, group in sorted(groups.items())}


@dataclass(frozen=True)
class Comparison:
    """Paired comparison of system B against system A on the same cases (positive = B better)."""

    mean_difference: float
    low: float
    high: float
    b_better: int
    a_better: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.low > 0 or self.high < 0


def paired_bootstrap(
    a: Sequence[CaseResult], b: Sequence[CaseResult], resamples: int = 5000, seed: int = 7
) -> Comparison:
    """Mean reciprocal-rank difference B - A, with a 95% bootstrap interval over the questions."""
    if len(a) != len(b) or not a:
        raise ValueError("both systems must have results for the same, non-empty set of cases")
    if any(x.case_id != y.case_id for x, y in zip(a, b, strict=True)):
        raise ValueError("results are not in the same case order")
    diffs = [y.reciprocal_rank - x.reciprocal_rank for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return Comparison(
        mean_difference=sum(diffs) / n,
        low=means[int(0.025 * resamples)],
        high=means[int(0.975 * resamples) - 1],
        b_better=sum(1 for d in diffs if d > 1e-12),
        a_better=sum(1 for d in diffs if d < -1e-12),
        ties=sum(1 for d in diffs if abs(d) <= 1e-12),
    )


# --------------------------------------------------------------------------------------- report


@dataclass
class EvalRun:
    """Everything one evaluation produced, so the report is a pure function of it."""

    cases: list[EvalCase]
    systems: dict[str, list[CaseResult]] = field(default_factory=dict)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown(run: EvalRun, baseline: str, depth: int = DEFAULT_DEPTH) -> str:
    """The human-readable ablation report that goes into docs/eval/."""
    names = list(run.systems)
    summaries = {name: summarize(results) for name, results in run.systems.items()}
    lines = [
        "# Retrieval ablation (M7)",
        "",
        f"{len(run.cases)} questions, each labelled with the chunk(s) that can answer it. "
        f"MRR looks `{depth}` results deep. Every system ran on the same questions. Latency is per query on "
        "this machine with query embeddings served from the local cache; an uncached OpenAI embedding call "
        "adds roughly 300 ms to dense and hybrid.",
        "",
        "## Overall",
        "",
        "| System | Hit@1 | Hit@3 | Hit@5 | MRR | Median latency |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        s = summaries[name]
        lines.append(
            f"| {name} | {_pct(s.hits[1])} | {_pct(s.hits[3])} | {_pct(s.hits[5])} | {s.mrr:.3f} | {s.median_ms:.0f} ms |"
        )

    lines += [
        "",
        "## By query style (MRR / Hit@1)",
        "",
        "| Style | n | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    per_style = {
        name: summarize_by(results, run.cases, lambda c: c.style)
        for name, results in run.systems.items()
    }
    for style in sorted({c.style for c in run.cases}):
        n = per_style[names[0]][style].cases
        cells = [
            f"{per_style[name][style].mrr:.3f} / {_pct(per_style[name][style].hits[1])}"
            for name in names
        ]
        lines.append(f"| {style} | {n} | " + " | ".join(cells) + " |")

    authors = sorted({c.author for c in run.cases})
    if len(authors) > 1:
        lines += [
            "",
            "## By author of the question (MRR)",
            "",
            "| Author | n | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        per_author = {
            name: summarize_by(results, run.cases, lambda c: c.author)
            for name, results in run.systems.items()
        }
        for author in authors:
            n = per_author[names[0]][author].cases
            lines.append(
                f"| {author} | {n} | "
                + " | ".join(f"{per_author[name][author].mrr:.3f}" for name in names)
                + " |"
            )

    lines += [
        "",
        f"## Is the difference real? (each system against `{baseline}`, MRR, 95% bootstrap interval)",
        "",
        "| System | MRR difference | 95% interval | Better / worse / same | Verdict |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        if name == baseline:
            continue
        c = paired_bootstrap(run.systems[baseline], run.systems[name])
        verdict = (
            "better"
            if c.significant and c.mean_difference > 0
            else "worse"
            if c.significant
            else "not distinguishable from noise"
        )
        lines.append(
            f"| {name} | {c.mean_difference:+.3f} | [{c.low:+.3f}, {c.high:+.3f}] | {c.b_better} / {c.a_better} / {c.ties} | {verdict} |"
        )

    lines += ["", "## Questions the final system misses at rank 1", ""]
    final = names[-1]
    by_id = {c.id: c for c in run.cases}
    misses = [r for r in run.systems[final] if r.rank != 1]
    if not misses:
        lines.append("None.")
    for r in misses:
        case = by_id[r.case_id]
        found = f"rank {r.rank}" if r.rank else f"not in top {depth}"
        lines.append(
            f'- **{case.id}** ({case.style}) "{case.query}" wanted {"/".join(case.doc_ids)} containing {" or ".join(case.contains)!r}; '
            f"first relevant at {found}. Top results: {'; '.join(r.top_chunks)}"
        )
    return "\n".join(lines) + "\n"
