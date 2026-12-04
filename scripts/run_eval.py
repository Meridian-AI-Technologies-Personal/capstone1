"""M7: compare dense, BM25, hybrid and hybrid + rerank on the chunk-labelled question set.

Usage:  python scripts/run_eval.py                 run all four systems, print the tables, write the report
        python scripts/run_eval.py --validate      only check that every label matches a chunk (no API calls)
        python scripts/run_eval.py --no-write      print only, leave docs/eval/ untouched

Reads kb/eval/retrieval_set.jsonl. To add your own held-out questions, append rows with
"author": "<your name>" (see docs/eval/README.md); the report then splits the results by author.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.rag.chunking import chunk_documents  # noqa: E402
from app.rag.embedder import EmbeddingError  # noqa: E402
from app.rag.evaluation import (  # noqa: E402
    EvalRun,
    evaluate,
    label_cases,
    load_cases,
    render_markdown,
    summarize,
)
from app.rag.hybrid import open_hybrid_retriever  # noqa: E402
from app.rag.ingest import load_documents  # noqa: E402
from app.rag.reranker import RerankerError, open_reranking_retriever  # noqa: E402
from app.rag.retriever import open_bm25_retriever, open_dense_retriever  # noqa: E402
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError  # noqa: E402

CASES = ROOT / "kb" / "eval" / "retrieval_set.jsonl"
REPORT_DIR = ROOT / "docs" / "eval"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="only check the labels")
    parser.add_argument("--no-write", action="store_true", help="do not write docs/eval/")
    args = parser.parse_args()

    try:
        cases = load_cases(CASES)
        chunks = chunk_documents(load_documents())
        labels = label_cases(cases, chunks)
    except ValueError as error:
        print(f"ERROR: {error}")
        return 2

    styles = {}
    for case in cases:
        styles[case.style] = styles.get(case.style, 0) + 1
    print(f"{len(cases)} cases, all labels match a chunk. Styles: {styles}")
    print(
        f"Relevant chunks per case: min {min(len(v) for v in labels.values())}, max {max(len(v) for v in labels.values())}"
    )
    if args.validate:
        return 0

    try:
        settings = get_settings()
        dense = open_dense_retriever(settings)
        keyword = open_bm25_retriever(settings)
        hybrid = open_hybrid_retriever(settings)
        full = open_reranking_retriever(settings)
        print("Loading the reranker model (first run downloads it) ...")
        full.warm_up()

        systems = {
            "dense": lambda q, k: dense.search(q, k=k),
            "bm25": lambda q, k: keyword.search(q, k=k),
            "hybrid": lambda q, k: hybrid.search(q, k=k),
            "hybrid + rerank": lambda q, k: full.search(q, k=k),
        }
        run = EvalRun(cases=cases)
        for name, search in systems.items():
            print(f"running {name} ...")
            run.systems[name] = evaluate(search, cases, labels)
    except (
        EmbeddingError,
        RerankerError,
        IndexNotBuiltError,
        IndexMismatchError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        return 2

    print()
    print(f"{'system':<18}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'MRR':>8}{'median ms':>11}")
    for name, results in run.systems.items():
        s = summarize(results)
        print(
            f"{name:<18}{s.hits[1]:>8.3f}{s.hits[3]:>8.3f}{s.hits[5]:>8.3f}{s.mrr:>8.3f}{s.median_ms:>11.0f}"
        )

    report = render_markdown(run, baseline="dense")
    if args.no_write:
        print()
        print(report)
        return 0

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "retrieval-ablation.md").write_text(report, encoding="utf-8")
    raw = {
        name: [{"case": r.case_id, "rank": r.rank, "ms": round(r.milliseconds, 1)} for r in results]
        for name, results in run.systems.items()
    }
    (REPORT_DIR / "retrieval-ablation.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print(f"\nWrote {REPORT_DIR / 'retrieval-ablation.md'} and retrieval-ablation.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
