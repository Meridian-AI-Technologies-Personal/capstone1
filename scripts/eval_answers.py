"""Measure the whole knowledge-base answer path on every labelled question.

Usage:  python scripts/eval_answers.py            all questions (calls the LLM; a few minutes)
        python scripts/eval_answers.py --limit 10 a quick check on the first 10 of each kind

Writes docs/eval/answers.md and docs/eval/answers.json (the latter holds every reply, so you can
read what was actually said).

Unanswerable questions: the target is that at least 95% get a ticket offer, never an answer.
Answerable questions: how many are answered, and for golden rows whether the answer contains the
required facts and avoids the forbidden ones. The fact check is literal text matching, so a correct
answer worded differently ("25%" for "25 percent") counts as a miss. Each literal miss is therefore
checked again by a judge model that compares meaning; the report gives both rates.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.calibration import wilson_interval  # noqa: E402
from app.rag.chunking import chunk_documents  # noqa: E402
from app.rag.confidence import Resolution  # noqa: E402
from app.rag.embedder import EmbeddingError  # noqa: E402
from app.rag.evaluation import label_cases, load_cases  # noqa: E402
from app.rag.faithfulness import facts_stated  # noqa: E402
from app.rag.ingest import load_documents  # noqa: E402
from app.rag.reranker import RerankerError  # noqa: E402
from app.rag.service import UNAVAILABLE_OFFER, open_answer_service  # noqa: E402
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError  # noqa: E402
from scripts.calibrate_confidence import load_questions  # noqa: E402

REPORT = ROOT / "docs" / "eval" / "answers.md"
RAW = ROOT / "docs" / "eval" / "answers.json"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*`,]", "", text)).casefold()


def missing_facts(answer: str, include: list[str], exclude: list[str]) -> list[str]:
    """Required facts that are absent, and forbidden ones that are present."""
    text = norm(answer)
    problems = [f"missing '{fact}'" for fact in include if norm(fact) not in text]
    problems += [f"contains forbidden '{fact}'" for fact in exclude if norm(fact) in text]
    return problems


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(share * len(ordered)) - 1))]


def rate(label: str, hits: int, total: int) -> str:
    low, high = wilson_interval(hits, total)
    return f"| {label} | {hits} of {total} | {hits / total:.1%} | {low:.1%} to {high:.1%} |"


def render(rows: list[dict]) -> str:
    unanswerable = [r for r in rows if not r["answerable"]]
    answerable = [r for r in rows if r["answerable"]]
    leaked = [r for r in unanswerable if r["resolution"] == "answer"]
    answered = [r for r in answerable if r["resolution"] == "answer"]
    golden = [r for r in answered if r["problems"] is not None]
    labelled = [r for r in answered if r["cited_relevant"] is not None]
    times = [r["ms"] for r in rows]
    llm_times = [r["ms"] for r in rows if r["model"]]
    models = sorted({r["model"] for r in rows if r["model"]})

    lines = [
        "# Grounded answer evaluation",
        "",
        f"{len(rows)} questions through the full path. Models that replied: {', '.join(models) or 'none'}.",
        "",
        "| Measure | Count | Rate | 95% interval |",
        "|---|---|---|---|",
    ]
    if unanswerable:
        lines.append(
            rate(
                "Unanswerable: ticket offered (target at least 95%)",
                len(unanswerable) - len(leaked),
                len(unanswerable),
            )
        )
    if answerable:
        lines.append(rate("Answerable: answered", len(answered), len(answerable)))
    if golden:
        lines.append(
            rate(
                "Answered golden questions with all required facts (literal wording)",
                sum(not r["problems"] for r in golden),
                len(golden),
            )
        )
        if all("meaning_problems" in r for r in golden):
            lines.append(
                rate(
                    "Answered golden questions with all required facts (by meaning)",
                    sum(not r["meaning_problems"] for r in golden),
                    len(golden),
                )
            )
    if labelled:
        lines.append(
            rate(
                "Answered benchmark questions citing a labelled chunk",
                sum(r["cited_relevant"] for r in labelled),
                len(labelled),
            )
        )
    lines += [
        "",
        f"Model unavailable: {sum(r['unavailable'] for r in rows)}. "
        f"Latency median {percentile(times, 0.5):.0f} ms, p95 {percentile(times, 0.95):.0f} ms"
        + (
            f"; questions that reached the model: p95 {percentile(llm_times, 0.95):.0f} ms."
            if llm_times
            else "."
        ),
        "",
        "## Unanswerable questions that were answered (read every one)",
        "",
    ]
    lines += [f'- "{r["query"]}": {r["text"]}' for r in leaked] or ["None."]
    lines += ["", "## Answerable questions that got a ticket offer", ""]
    lines += [
        f'- "{r["query"]}" (gate {r["verdict"]}): {r["reason"]}'
        for r in answerable
        if r["resolution"] == "ticket"
    ] or ["None."]
    lines += [
        "",
        "## Answered golden questions that failed the literal fact check",
        "",
        "`reworded` means a judge model found the fact stated in other words; `omitted` means it is really missing.",
        "",
    ]
    lines += [
        f'- "{r["query"]}": {"; ".join(r["problems"])} ({"omitted: " + ", ".join(r["meaning_problems"]) if r.get("meaning_problems") else "reworded"}). Answer: {r["text"]}'
        for r in golden
        if r["problems"]
    ] or ["None."]
    lines += ["", "## Answered benchmark questions that cited no labelled chunk", ""]
    lines += [
        f'- "{r["query"]}" cited {", ".join(r["sources"])}. Answer: {r["text"]}'
        for r in labelled
        if not r["cited_relevant"]
    ] or ["None."]
    return "\n".join(lines) + "\n"


def _judge_llm():
    from app.core.config import get_settings
    from app.llm.client import FallbackLLMClient, OpenAIChatClient

    settings = get_settings()
    key = settings.openai_api_key.get_secret_value()
    names = dict.fromkeys(("gpt-4.1", settings.llm_model))
    return FallbackLLMClient(*[OpenAIChatClient(key, name, timeout=60) for name in names])


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        help="first N answerable and N unanswerable questions; nothing is written",
    )
    args = parser.parse_args()

    golden = {
        row["query"].strip(): row
        for row in map(
            json.loads,
            (ROOT / "kb" / "eval" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        if row["route"] == "rag_answer"
    }
    try:
        cases = load_cases(ROOT / "kb" / "eval" / "retrieval_set.jsonl")
        chunks = chunk_documents(load_documents())
        labels = label_cases(cases, chunks)
        relevant = {  # query -> {(doc id, section)} that count as a correct citation
            c.query: {(ch.doc_id, ch.section_path) for ch in chunks if ch.chunk_id in labels[c.id]}
            for c in cases
        }
        questions = load_questions()
        if args.limit:
            questions = [
                q
                for flag in (True, False)
                for q in [x for x in questions if x[1] is flag][: args.limit]
            ]

        service = open_answer_service()
        service.ask("warm up the models")  # so the first timing does not include model loading
        rows = []
        for number, (query, answerable, _) in enumerate(questions, start=1):
            reply = service.ask(query)
            answered = reply.resolution is Resolution.ANSWER
            row = golden.get(query)
            rows.append(
                {
                    "query": query,
                    "answerable": answerable,
                    "resolution": reply.resolution.value,
                    "verdict": reply.verdict.value,
                    "reason": reply.reason,
                    "text": reply.text if answered else "",
                    "sources": [f"{s.doc_id} {s.section}" for s in reply.sources],
                    "model": reply.model,
                    "ms": round(reply.milliseconds),
                    "unavailable": reply.text == UNAVAILABLE_OFFER,
                    "problems": missing_facts(
                        reply.text, row.get("include", []), row.get("exclude", [])
                    )
                    if row and answered
                    else None,
                    "cited_relevant": any(
                        (s.doc_id, s.section) in relevant[query] for s in reply.sources
                    )
                    if query in relevant and answered
                    else None,
                }
            )
            if number % 20 == 0:
                print(f"  {number}/{len(questions)}", flush=True)
    except (
        EmbeddingError,
        RerankerError,
        IndexNotBuiltError,
        IndexMismatchError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        return 2

    judge_llm = _judge_llm()
    for row in rows:
        if row["problems"] is None:
            continue
        missing = [
            p.removeprefix("missing '").removesuffix("'")
            for p in row["problems"]
            if p.startswith("missing '")
        ]
        forbidden = [p for p in row["problems"] if not p.startswith("missing '")]
        row["meaning_problems"] = (
            facts_stated(judge_llm, row["text"], missing) if missing else []
        ) + forbidden

    text = render(rows)
    print(text)
    if not args.limit:
        REPORT.write_text(text, encoding="utf-8")
        RAW.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
