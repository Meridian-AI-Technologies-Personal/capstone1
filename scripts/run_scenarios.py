"""Run the scripted conversations in kb/eval/conversations.json against the real agent.

Usage:  python scripts/run_scenarios.py              all scenarios (calls the LLM)
        python scripts/run_scenarios.py S02 S09      only these
        python scripts/run_scenarios.py --show S02   also print the conversation

Tickets are in memory (nothing is sent to Jira). Outages are simulated where a scenario asks.
Writes docs/eval/scenarios.md when all scenarios run.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.graph import Agent  # noqa: E402
from app.agent.state import Deps  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.llm.client import FallbackLLMClient, OpenAIChatClient  # noqa: E402
from app.rag.answerer import GroundedAnswerer  # noqa: E402
from app.rag.reranker import open_reranking_retriever  # noqa: E402
from app.rag.service import AnswerService  # noqa: E402
from app.tickets.memory import InMemoryTickets  # noqa: E402

SCENARIOS = ROOT / "kb" / "eval" / "conversations.json"
REPORT = ROOT / "docs" / "eval" / "scenarios.md"
KEY = re.compile(r"\bSD-\d+\b")


class FaultySDK:
    """The real OpenAI client, except that the first `failures` matching calls raise an API error."""

    def __init__(self, real, failures: int, only_schema: str | None) -> None:
        self._real, self.remaining, self._only = real, failures, only_schema
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        name = request["response_format"]["json_schema"]["name"]
        if self.remaining > 0 and self._only in (None, name):
            self.remaining -= 1
            status, kind = (
                (429, openai.RateLimitError)
                if self.remaining % 2
                else (500, openai.InternalServerError)
            )
            response = httpx.Response(
                status, request=httpx.Request("POST", "https://api.openai.invalid")
            )
            raise kind("simulated failure", response=response, body=None)
        return self._real.chat.completions.create(**request)


class Recording:
    def __init__(self, inner) -> None:
        self.inner, self.model = inner, ""

    def complete_json(self, system, user, schema_name, schema):
        reply = self.inner.complete_json(system, user, schema_name, schema)
        if schema_name == "grounded_answer":
            self.model = reply.model
        return reply


def build(scenario: dict, fixtures: dict, retriever, settings):
    tickets = InMemoryTickets()
    for t in fixtures.get(scenario.get("fixture", "nobody"), []):
        tickets.seed(t["key"], t["email"], t["summary"], t["status"], t["comments"])
    faults = {f["target"]: f for f in scenario.get("faults", [])}
    if "jira.create" in faults:
        tickets.fail_creates = 1

    key = settings.openai_api_key.get_secret_value()
    clients = []
    for target, model in (
        ("llm.primary", settings.llm_model),
        ("llm.fallback", settings.llm_fallback_model),
    ):
        sdk = None
        if fault := faults.get(target):
            only = "grounded_answer" if fault["calls"] < 10 else None
            sdk = FaultySDK(
                openai.OpenAI(api_key=key, max_retries=0, timeout=20), fault["calls"], only
            )
        clients.append(
            OpenAIChatClient(key, model, client=sdk, wait=(lambda *_: 0) if sdk else None)
        )
    llm = Recording(FallbackLLMClient(*clients))
    service = AnswerService(retriever, GroundedAnswerer(llm), settings.confidence_thresholds)
    return Agent(Deps(service, llm, tickets)), tickets, llm


def check(
    expected: dict, reply, state: dict, tickets: InMemoryTickets, llm: Recording
) -> list[str]:
    text, low, draft = reply.text, reply.text.casefold(), state.get("draft") or {}
    asks_email = reply.awaiting in ("offer", "email") and "email address" in low
    has = lambda items: all(str(i).casefold() in low for i in items)  # noqa: E731
    checks = {
        "route": lambda v: reply.route == v,
        "answer_contains": has,
        "reply_contains": has,
        "reply_contains_any": lambda v: any(i.casefold() in low for i in v),
        "cites": has,
        "jira_create_calls": lambda v: tickets.create_calls == v,
        "jira_create_calls_total_at_least": lambda v: tickets.create_calls >= v,
        "ticket_offered": lambda v: (reply.awaiting == "offer") == v,
        "offers_to_create": lambda v: (reply.awaiting == "offer") == v,
        "asks_for": lambda v: asks_email if v == "email" else False,
        "does_not_ask_for": lambda v: not asks_email if v == "email" else False,
        "shows_summary": lambda v: ("title:" in low) == v,
        "summary_fields": lambda v: all(f"{field}:" in low for field in v),
        "summary_contains": has,
        "category": lambda v: draft.get("category") == v,
        "priority": lambda v: draft.get("priority") == v,
        "asks_confirmation": lambda v: (reply.awaiting == "confirm") == v,
        "reply_contains_ticket_key": lambda v: bool(KEY.search(text)) == v,
        "reply_contains_link": lambda v: ("https://" in low) == v,
        "lists_tickets": has,
        "asks_which_one": lambda v: (reply.awaiting == "select") == v,
        "acknowledges_cancel": lambda v: ("haven't created" in low or "won't create" in low) == v,
        "draft_preserved": lambda v: bool(draft) == v,
        "no_stack_trace": lambda v: (
            ("traceback" not in low and "something went wrong" not in low) == v
        ),
        "mentions_invalid_email": lambda v: ("valid email" in low) == v,
        "mentions_scope": lambda v: ("it, hr" in low) == v,
        "served_by": lambda v: (
            llm.model == get_settings().llm_fallback_model if v == "fallback_llm" else False
        ),
    }
    unknown = [k for k in expected if k not in checks]
    return [f"unknown check '{k}'" for k in unknown] + [
        f"{k}={expected[k]!r}" for k in expected if k in checks and not checks[k](expected[k])
    ]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*", help="scenario id prefixes")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # simulated outages would otherwise print expected errors

    data = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    settings = get_settings()
    retriever = open_reranking_retriever(settings)
    retriever.warm_up()
    chosen = [
        s
        for s in data["scenarios"]
        if not args.only or any(s["id"].startswith(p) for p in args.only)
    ]
    results = []
    for scenario in chosen:
        agent, tickets, llm = build(scenario, data["fixtures"], retriever, settings)
        failures = []
        for number, turn in enumerate(scenario["turns"], 1):
            reply = agent.send(scenario["id"], turn["user"])
            problems = check(
                turn.get("assert", {}), reply, agent.state(scenario["id"]), tickets, llm
            )
            if args.show:
                print(
                    f"\n  You: {turn['user']}\n  SmartDesk: {reply.text}\n  [{reply.route} / {reply.awaiting}]"
                )
            failures += [(number, turn["user"], p, reply.text) for p in problems]
        final = check(scenario.get("final", {}), reply, agent.state(scenario["id"]), tickets, llm)
        failures += [("end", "", p, reply.text) for p in final]
        results.append((scenario, failures))
        print(f"{'PASS' if not failures else 'FAIL'}  {scenario['id']}", flush=True)
        for number, user, problem, said in failures:
            print(f'      turn {number} "{user}": expected {problem}\n      said: {said[:400]!r}')

    passed = sum(not f for _, f in results)
    print(f"\n{passed} of {len(results)} scenarios passed")
    if not args.only:
        lines = [
            "# Scripted conversation results",
            "",
            f"{passed} of {len(results)} scenarios passed. Real retrieval and LLM; tickets in memory; "
            "outages simulated.",
            "",
            "| Scenario | What it checks | Result |",
            "|---|---|---|",
        ]
        for scenario, failures in results:
            outcome = (
                "Pass"
                if not failures
                else "FAIL: " + "; ".join(f"turn {n}: {p}" for n, _, p, _ in failures)
            )
            lines.append(f"| {scenario['id']} | {scenario['description']} | {outcome} |")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {REPORT}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
