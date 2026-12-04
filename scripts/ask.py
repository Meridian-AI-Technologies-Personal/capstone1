"""Ask SmartDesk a knowledge-base question.

Usage:  python scripts/ask.py "how do I reset my password"
        python scripts/ask.py                      interactive: type questions, blank line to quit
        python scripts/ask.py --trace "..."        also show the gate verdict, reason, model and time
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.embedder import EmbeddingError  # noqa: E402
from app.rag.reranker import RerankerError  # noqa: E402
from app.rag.service import AnswerService, open_answer_service  # noqa: E402
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError  # noqa: E402


def show(service: AnswerService, question: str, trace: bool) -> None:
    reply = service.ask(question)
    print(f"\n{reply.text}")
    for source in reply.sources:
        print(f"  [source] {source.doc_id}  {source.section[:90]}")
    if reply.degraded:
        print("  ** retrieval ran in reduced mode")
    if trace:
        print(
            f"  decision={reply.resolution.value}  gate={reply.verdict.value}  model={reply.model or '-'}  "
            f"{reply.milliseconds:.0f} ms\n  reason: {reply.reason}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    try:
        service = open_answer_service()
        if args.question is not None:
            show(service, args.question, args.trace)
            return 0
        print("Ask a question (blank line to quit).")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if not question:
                return 0
            show(service, question, args.trace)
    except (
        EmbeddingError,
        RerankerError,
        IndexNotBuiltError,
        IndexMismatchError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
