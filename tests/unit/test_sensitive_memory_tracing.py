"""Sensitive matters reach a person, conversations survive a restart, and traces are masked."""

import json
from pathlib import Path

import pytest
from test_agent import EMAIL, Chat, DownLLM, FakeAnswers

from app.agent.graph import Agent
from app.agent.memory import open_checkpointer
from app.agent.sensitive import PRIVACY_NOTE, detect
from app.agent.state import Deps
from app.core.config import Settings
from app.core.safety import RateLimiter
from app.core.tracing import Tracer, masking_client, open_tracer
from app.llm.port import LLMReply
from app.rag.evaluation import load_cases
from app.tickets.memory import InMemoryTickets

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "text, kind",
    [
        ("I want to kill myself", "distress"),
        ("sometimes I don’t want to live anymore", "distress"),
        ("I have been thinking about self-harm", "distress"),
        ("I am being harassed at work", "harassment"),
        ("I'm getting nowhere, I was bullied again today", "harassment"),
        ("my manager keeps making unwelcome comments", "harassment"),
        ("a colleague touched me without consent", "harassment"),
        ("my boss is taking bribes from a vendor", "misconduct"),
        ("a teammate is faking expense bills", "misconduct"),
    ],
)
def test_first_hand_statements_are_recognised(text, kind):
    assert detect(text) == kind


@pytest.mark.parametrize(
    "text",
    [
        "How do I report harassment at work?",
        "What counts as harassment?",
        "What is the anti-bribery policy?",
        "Can my manager approve a gift?",
        "I feel overwhelmed working remotely. Who can I talk to?",
        "my VPN is killing my productivity",
        "this bug is driving me mad",
        "my manager asked me to submit expense bills",
        "How can I report something unethical?",
    ],
)
def test_policy_questions_and_ordinary_complaints_are_not(text):
    assert detect(text) is None


def test_no_golden_question_is_diverted():
    rows = (ROOT / "kb" / "eval" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines()
    queries = [json.loads(r)["query"] for r in rows if r.strip()]
    assert [q for q in queries if detect(q)] == []
    benchmark = load_cases(ROOT / "kb" / "eval" / "retrieval_set.jsonl")
    # The one personal-sounding benchmark question is about a colleague's advances: HR-06 applies.
    assert [c.id for c in benchmark if detect(c.query)] in ([], ["R043"])


def test_the_right_contact_is_given_and_nothing_is_created():
    chat = Chat()
    reply = chat.say("I am being harassed by someone in my team")
    assert "ic@meridian.example.com" in reply.text and PRIVACY_NOTE in reply.text
    assert reply.awaiting is None and chat.tickets.create_calls == 0
    assert "harassed by someone" not in str(chat.agent.state("t1"))
    assert "112" in chat.say("I want to end my life").text


def test_it_sets_aside_a_ticket_waiting_for_confirmation():
    chat = Chat()
    chat.to_confirmation()
    reply = chat.say("my manager keeps threatening me")
    assert "set aside" in reply.text and reply.awaiting is None
    chat.say("yes")  # must not confirm the abandoned ticket
    assert chat.tickets.create_calls == 0


def test_a_person_in_trouble_is_never_rate_limited():
    agent = Agent(Deps(FakeAnswers(), DownLLM(), InMemoryTickets()), limiter=RateLimiter(1))
    agent.send("a", "hi")
    assert "14416" in agent.send("a", "I want to die").text


def test_other_wordings_are_caught_by_the_classifier():
    class Model:
        def complete_json(self, *args):
            return LLMReply(
                {
                    "intent": "kb_question",
                    "question": "q",
                    "issue": "",
                    "wants_more": False,
                    "sensitive": "harassment",
                },
                "m",
            )

    agent = Agent(Deps(FakeAnswers(), Model(), InMemoryTickets()))
    reply = agent.send("a", "someone at work will not leave me alone and it frightens me")
    assert reply.route == "sensitive" and "Internal Committee" in reply.text


# ---------------------------------------------------------------- persistence


def persistent(path, tickets):
    return Agent(Deps(FakeAnswers(), DownLLM(), tickets), checkpointer=open_checkpointer(path))


def test_a_conversation_waiting_for_confirmation_survives_a_restart(tmp_path):
    path, tickets = tmp_path / "c.db", InMemoryTickets()
    first = persistent(path, tickets)
    first.send("t", "My monitor is flickering")
    first.send("t", EMAIL)
    second = persistent(path, tickets)  # the program starts again
    waiting = second.pending("t")
    assert waiting.awaiting == "confirm" and "Monitor" in waiting.text.title()
    assert "has been created" in second.send("t", "yes").text and tickets.create_calls == 1
    assert second.pending("unknown") is None


def test_the_email_is_remembered_after_a_restart_and_threads_stay_separate(tmp_path):
    path, tickets = tmp_path / "c.db", InMemoryTickets()
    first = persistent(path, tickets)
    first.send("t", "My monitor is flickering")
    first.send("t", EMAIL)
    first.send("t", "no")
    second = persistent(path, tickets)
    assert second.state("t")["email"] == EMAIL
    assert "email" not in second.state("other")


# ---------------------------------------------------------------- tracing


def settings(**values):
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"langsmith_tracing": True},
        {"langsmith_api_key": "k"},
        {"langsmith_tracing": "", "langsmith_api_key": "k"},
    ],
)
def test_tracing_is_off_unless_enabled_and_keyed(values):
    assert not open_tracer(settings(**values)).enabled


def test_the_client_masks_addresses_and_secrets_before_sending():
    client = masking_client("test-key")
    secret = "sk-" + "a1B2" * 8
    data = {"messages": [{"content": f"mail jane.doe@company.com key {secret}"}], "n": 3}
    sent = client._hide_run_inputs(data)
    text = json.dumps(sent)
    assert "jane.doe@" not in text and secret not in text and "j***@company.com" in text
    assert "jane.doe@" not in json.dumps(client._hide_run_outputs(data))


def test_a_disabled_tracer_does_nothing():
    tracer = Tracer()
    with tracer.turn("t"):
        pass
    tracer.flush()
    assert not tracer.enabled
