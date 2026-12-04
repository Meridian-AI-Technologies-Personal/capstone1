"""Score the faithfulness and relevance of real answers, optionally as a LangSmith experiment.

Usage:  python scripts/eval_faithfulness.py                 local run, writes docs/eval/faithfulness.md
        python scripts/eval_faithfulness.py --limit 10      quick check, writes nothing
        python scripts/eval_faithfulness.py --langsmith     also record it in LangSmith

Questions: the answerable ones in the golden set and the retrieval benchmark. Calls OpenAI twice
per question (one answer, one judgement). Ticket offers are not answers, so they are not scored.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import mask  # noqa: E402
from app.core.tracing import open_tracer  # noqa: E402
from app.llm.client import FallbackLLMClient, OpenAIChatClient  # noqa: E402
from app.llm.port import LLMError  # noqa: E402
from app.rag.chunking import chunk_documents  # noqa: E402
from app.rag.confidence import Resolution  # noqa: E402
from app.rag.evaluation import load_cases  # noqa: E402
from app.rag.faithfulness import judge, summarize  # noqa: E402
from app.rag.ingest import load_documents  # noqa: E402
from app.rag.service import open_answer_service  # noqa: E402

REPORT = ROOT / "docs" / "eval" / "faithfulness.md"
DATASET = "smartdesk-answerable-questions"
DEFAULT_JUDGE = "gpt-4.1"
TARGET = 0.90


def questions() -> list[str]:
    golden = (ROOT / "kb" / "eval" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in golden if line.strip()]
    asked = [r["query"] for r in rows if r.get("route") == "rag_answer"]
    asked += [c.query for c in load_cases(ROOT / "kb" / "eval" / "retrieval_set.jsonl")]
    return list(dict.fromkeys(asked))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="score only the first N questions")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="model that judges the answers")
    parser.add_argument("--langsmith", action="store_true", help="record a LangSmith experiment")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    settings = get_settings()
    service = open_answer_service(settings)
    key = settings.openai_api_key.get_secret_value()
    names = dict.fromkeys((args.judge, settings.llm_model))
    judge_llm = FallbackLLMClient(*[OpenAIChatClient(key, n, timeout=60) for n in names])
    chunks = {c.chunk_id: c.text_embed for c in chunk_documents(load_documents())}
    asked = questions()[: args.limit]

    def run(question: str) -> dict:
        """One question through the real answer path, then judged."""
        reply = service.ask(question)
        if reply.resolution is not Resolution.ANSWER:
            return {"question": question, "answered": False}
        verdict = judge(
            judge_llm, question, reply.text, [chunks[s.chunk_id] for s in reply.sources]
        )
        return {"question": question, "answered": True, "answer": reply.text, "verdict": verdict}

    _safely(run)(asked[0])  # load models and create both clients before running in parallel
    if args.langsmith:
        results = _with_langsmith(settings, asked, run)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = []
            for number, result in enumerate(pool.map(_safely(run), asked), 1):
                results.append(result)
                if number % 25 == 0:
                    print(f"{number} of {len(asked)}", flush=True)

    judged = [r["verdict"] for r in results if r.get("verdict")]
    failed = sum(1 for r in results if r.get("error"))
    summary = summarize(judged)
    lines = [
        "# Faithfulness and relevance",
        "",
        f"{len(asked)} answerable questions; {summary.answers} answers scored, "
        f"{sum(1 for r in results if r.get('answered') is False)} got a ticket offer instead, "
        f"{failed} could not be scored. Judge: `{args.judge}`. Answers: `{settings.llm_model}`.",
        "",
        "| Measure | Result | Target |",
        "|---|---|---|",
        f"| Faithfulness (mean over answers) | {summary.mean_faithfulness:.3f} | at least {TARGET:.2f} |",
        f"| Claims supported by the cited sources | {summary.claim_support:.3f} | |",
        f"| Answers with every claim supported | {summary.fully_supported} of {summary.answers} | |",
        f"| Answers that address the question | {summary.relevant} of {summary.answers} | |",
        "",
        "Judged by a language model from the same provider as the answering model, so treat the "
        "scores as an estimate and read the cases below.",
        "",
        "## Claims marked unsupported",
        "",
    ]
    flagged = [r for r in results if r.get("verdict") and r["verdict"].unsupported]
    lines += [f"- **{r['question']}**: " + " / ".join(r["verdict"].unsupported) for r in flagged]
    lines += ["None."] if not flagged else []
    lines += ["", "## Answers judged not to address the question", ""]
    off = [r for r in results if r.get("verdict") and not r["verdict"].relevant]
    lines += [f"- **{r['question']}**: {r['answer']}" for r in off] or ["None."]
    report = "\n".join(lines) + "\n"
    print("\n".join(lines[:12]))
    if args.limit is None:
        REPORT.write_text(report, encoding="utf-8")
        print(f"Wrote {REPORT}")
    return 0 if summary.mean_faithfulness >= TARGET else 1


def _safely(run):
    def wrapped(question: str) -> dict:
        try:
            return run(question)
        except LLMError as error:
            return {"question": question, "error": mask(str(error))}

    return wrapped


def _with_langsmith(settings, asked: list[str], run) -> list[dict]:
    """The same run, recorded as an experiment over a LangSmith dataset."""
    tracer = open_tracer(settings)
    if not tracer.enabled:
        raise SystemExit("Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env first.")
    client = tracer._client
    if client.has_dataset(dataset_name=DATASET):
        dataset = client.read_dataset(dataset_name=DATASET)
    else:
        dataset = client.create_dataset(DATASET, description="Answerable help desk questions")
    existing = {e.inputs.get("question") for e in client.list_examples(dataset_id=dataset.id)}
    if new := [q for q in asked if q not in existing]:
        client.create_examples(dataset_id=dataset.id, inputs=[{"question": q} for q in new])
    examples = [
        e for e in client.list_examples(dataset_id=dataset.id) if e.inputs["question"] in set(asked)
    ]
    results: dict[str, dict] = {}

    def target(inputs: dict) -> dict:
        result = _safely(run)(inputs["question"])
        results[inputs["question"]] = result
        verdict = result.get("verdict")
        return {
            "answered": bool(result.get("answered")),
            "answer": result.get("answer", ""),
            "faithfulness": verdict.faithfulness if verdict else None,
            "relevant": verdict.relevant if verdict else None,
            "unsupported": list(verdict.unsupported) if verdict else [],
        }

    def faithfulness(run, example) -> dict:
        return {"key": "faithfulness", "score": (run.outputs or {}).get("faithfulness")}

    def relevance(run, example) -> dict:
        relevant = (run.outputs or {}).get("relevant")
        return {"key": "relevance", "score": None if relevant is None else float(relevant)}

    with tracer.turn("evaluation"):
        experiment = client.evaluate(
            target,
            data=examples,
            evaluators=[faithfulness, relevance],
            experiment_prefix="faithfulness",
            max_concurrency=4,
        )
        experiment.wait()
    tracer.flush()
    print(f"LangSmith experiment: {experiment.experiment_name}")
    return [results[q] for q in asked if q in results]


if __name__ == "__main__":
    sys.exit(main())
