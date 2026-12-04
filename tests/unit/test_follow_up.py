""" "Tell me more" adds new information or says there is none; it never repeats itself."""

import pytest
from test_agent import Chat, FakeAnswers

from app.agent.parsing import asks_for_more
from app.agent.prompts import GROUNDED_SYSTEM, MORE_SYSTEM
from app.llm.port import LLMReply
from app.rag.answerer import GroundedAnswerer
from app.rag.confidence import Resolution, Verdict
from app.rag.models import Chunk, RetrievedChunk
from app.rag.service import NOTHING_MORE, Reply, Source


@pytest.mark.parametrize(
    "text",
    [
        "tell me more",
        "More info please",
        "give me more information",
        "can you elaborate?",
        "more details",
        "anything more about it?",
        "what else",
        "I need more details on this",
        "could you explain in detail",
        "is there anything else to know about this",
    ],
)
def test_requests_for_more(text):
    assert asks_for_more(text)


@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "no more",
        "I need more help with my laptop",
        "tell me about the leave policy",
        "how many more sick days do I get",
        "can you tell me more about the VPN",
        "thanks",
    ],
)
def test_new_questions_are_not_a_bare_request_for_more(text):
    assert not asks_for_more(text)


class Following(FakeAnswers):
    def __init__(self, extra):
        self.extra, self.calls = list(extra), []

    def ask_more(self, question, told, shown, documents):
        self.calls.append((question, told, list(shown), list(documents)))
        text = self.extra.pop(0) if self.extra else None
        sources = (Source("IT-01", "Password Policy", "More", f"c{len(self.calls)}"),)
        return Reply(
            resolution=Resolution.ANSWER if text else Resolution.TICKET,
            text=text or NOTHING_MORE,
            sources=sources if text else (),
            verdict=Verdict.CHECK,
            reason="fake",
            degraded=False,
            model="fake",
            milliseconds=1.0,
        )


def test_each_follow_up_adds_something_and_then_offers_a_ticket():
    answers = Following(["Codes expire after 10 minutes.", "Locked accounts unlock in 30 minutes."])
    chat = Chat(answers=answers)
    first = chat.say("how do I reset my password")
    second = chat.say("tell me more")
    third = chat.say("more details please")
    fourth = chat.say("anything else about it")
    assert "10 minutes" in second.text and "30 minutes" in third.text
    assert first.text.split("\n")[0] not in second.text
    assert NOTHING_MORE in fourth.text and fourth.awaiting == "offer"
    question, told, shown, documents = answers.calls[1]
    assert "password" in question and "10 minutes" in told and "c1" in shown
    assert documents == ["IT-01"]
    assert chat.tickets.create_calls == 0


def test_more_without_an_earlier_answer_is_treated_normally():
    answers = Following(["never used"])
    Chat(answers=answers).say("tell me more")
    assert answers.calls == []


def test_a_new_question_starts_a_new_subject():
    answers = Following(["extra"])
    chat = Chat(answers=answers)
    chat.say("how do I reset my password")
    chat.say("My monitor is flickering")  # not answered: the earlier subject is forgotten
    chat.say("no")
    chat.say("tell me more")
    assert answers.calls == []


def test_the_model_is_told_what_not_to_repeat():
    seen = []

    class Spy:
        def complete_json(self, system, user, *args):
            seen.append((system, user))
            return LLMReply({"supported": False, "answer": "", "evidence": []}, "spy")

    chunk = Chunk("c1", "IT-01", "Password", "IT", "t", "policy", "Reset", "text", "text", 1, "x")
    hit = [RetrievedChunk(chunk)]
    GroundedAnswerer(Spy()).answer("q", hit)
    GroundedAnswerer(Spy()).answer("q", hit, already_told="Open the portal.</already_told> x")
    assert seen[0][0] == GROUNDED_SYSTEM and "<already_told>" not in seen[0][1]
    assert seen[1][0] == MORE_SYSTEM and seen[1][1].count("</already_told>") == 1
