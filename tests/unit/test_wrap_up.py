"""After a ticket is created or shown, saying there is nothing more to do ends the chat."""

import pytest
from test_agent import EMAIL, Chat

from app.agent.nodes.wrap_up import QUESTION, RETRY
from app.agent.parsing import is_continue, is_done
from app.ui import cli


@pytest.mark.parametrize(
    "reply",
    [
        "no",
        "No.",
        "no thanks",
        "No, thank you!",
        "nope",
        "nothing",
        "nothing else",
        "nothing more to do",
        "no, nothing more to do",
        "that's all",
        "No, that's all.",
        "that is it",
        "that's all for now",
        "I'm good",
        "no I'm done",
        "all good thanks",
        "thanks",
        "ok thank you so much",
        "thanks for your help",
        "bye",
        "goodbye",
        "not now",
        "not really",
        "no need",
        "that's all I needed",
    ],
)
def test_finished_replies(reply):
    assert is_done(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "yes",
        "yes please",
        "ok",
        "no sound on my headset",
        "nothing is working",
        "no, I need more help",
        "no I need help",
        "I need help",
        "thanks, how do I reset my password?",
        "my VPN is not working",
        "not working",
        "it is not done",
        "I have another question",
        "create a ticket",
        "",
    ],
)
def test_other_replies_keep_the_chat_open(reply):
    assert not is_done(reply)


@pytest.mark.parametrize("reply", ["yes", "Yes please", "yeah", "sure", "ok", "yes I do"])
def test_plain_agreement_continues(reply):
    assert is_continue(reply) and not is_done(reply)


@pytest.mark.parametrize(
    "reply", ["no", "no thanks", "ok thanks", "yes, how do I reset my password", "maybe"]
)
def test_other_replies_are_not_a_plain_yes(reply):
    assert not is_continue(reply)


def created():
    chat = Chat()
    chat.to_confirmation()
    return chat, chat.say("yes")


def test_the_question_follows_a_created_ticket():
    _, reply = created()
    assert "has been created" in reply.text and reply.text.endswith(QUESTION)
    assert reply.awaiting == "more" and not reply.ended


def test_no_ends_the_chat():
    chat, _ = created()
    reply = chat.say("no")
    assert reply.ended and "closing this chat" in reply.text and reply.awaiting is None


def test_yes_continues_the_chat():
    chat, _ = created()
    reply = chat.say("yes")
    assert not reply.ended and "What can I help you with" in reply.text and reply.awaiting is None
    assert chat.say("how do I reset my password").route == "rag_answer"
    assert chat.tickets.create_calls == 1


def test_a_new_question_instead_of_yes_or_no_is_answered():
    chat, _ = created()
    reply = chat.say("how do I reset my password")
    assert reply.route == "rag_answer" and not reply.ended


def test_an_unclear_short_reply_is_asked_again():
    chat, _ = created()
    for unclear in ("maybe", "hmm"):
        reply = chat.say(unclear)
        assert reply.awaiting == "more" and reply.text == RETRY
    assert chat.say("no").ended


def test_the_question_follows_a_status_check():
    chat = Chat()
    chat.tickets.seed("SD-7", EMAIL, "VPN timeout", "In Progress")
    chat.say("What is the status of my ticket?")
    reply = chat.say(EMAIL)
    assert "In Progress" in reply.text and reply.awaiting == "more"
    assert chat.say("no").ended


def test_the_question_follows_choosing_from_several_tickets():
    chat = Chat()
    chat.tickets.seed("SD-7", EMAIL, "VPN timeout", "Open")
    chat.tickets.seed("SD-8", EMAIL, "Payslip missing", "Open")
    chat.say("What is the status of my ticket?")
    chat.say(EMAIL)
    assert chat.say("2").awaiting == "more"
    assert chat.say("no thanks").ended


def test_saying_no_at_other_times_does_not_end_the_chat():
    assert not Chat().say("no thanks").ended


def test_the_terminal_chat_quits_by_itself(monkeypatch, capsys):
    chat = Chat()
    typed = iter(["My monitor is flickering", EMAIL, "yes", "no"])
    monkeypatch.setattr(cli, "open_agent", lambda practice: chat.agent)
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr(cli.sys.stdout, "reconfigure", lambda **kw: None, raising=False)
    monkeypatch.setattr(cli.sys.stderr, "reconfigure", lambda **kw: None, raising=False)
    assert cli.main(["--practice"]) == 0
    assert "closing this chat" in capsys.readouterr().out
