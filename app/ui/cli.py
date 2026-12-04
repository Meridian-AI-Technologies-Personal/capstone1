"""Terminal chat interface.

Usage:  python scripts/chat.py --practice     tickets stay on this computer (nothing sent to Jira)
        python scripts/chat.py                creates and reads real Jira tickets
        add --trace to see the route and what the agent is waiting for
"""

from __future__ import annotations

import argparse
import sys
import uuid

from app.agent.factory import open_agent
from app.rag.embedder import EmbeddingError
from app.rag.reranker import RerankerError
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError
from app.tickets.port import TicketError


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Chat with SmartDesk AI")
    parser.add_argument(
        "--practice", action="store_true", help="keep tickets in memory instead of Jira"
    )
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--resume", metavar="ID", help="continue a saved conversation")
    args = parser.parse_args(argv)
    try:
        agent = open_agent(practice=args.practice)
    except TicketError as error:
        print(f"ERROR: {error}\nOr use --practice to try the agent without Jira.")
        return 2
    except (
        EmbeddingError,
        RerankerError,
        IndexNotBuiltError,
        IndexMismatchError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        return 2

    thread = args.resume or uuid.uuid4().hex
    mode = (
        "PRACTICE mode: tickets are not sent to Jira"
        if args.practice
        else "LIVE mode: tickets go to Jira"
    )
    print(f"SmartDesk AI ({mode}). The first question loads the models. Type 'quit' to leave.")
    if args.practice is False:
        print(f"Conversation id: {thread}  (continue later with --resume {thread})")
    if args.resume and (waiting := agent.pending(thread)):
        print(f"\nSmartDesk: {waiting.text}")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if text.casefold() in {"quit", "exit"}:
            return 0
        reply = agent.send(thread, text)
        print(f"\nSmartDesk: {reply.text}")
        if args.trace:
            print(f"  [route={reply.route} awaiting={reply.awaiting or '-'}]")
        if reply.ended:
            return 0


if __name__ == "__main__":
    sys.exit(main())
