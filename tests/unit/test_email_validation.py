"""Only a well-formed address is accepted, and a mistyped one is pointed out."""

import pytest
from test_agent import EMAIL, Chat

from app.agent.parsing import find_email


@pytest.mark.parametrize(
    "text, found",
    [
        ("jane.doe@company.com", "jane.doe@company.com"),
        ("Sure, Jane.Doe@Company.com please", "jane.doe@company.com"),
        ("my email is jane@company.co.in.", "jane@company.co.in"),
        ("<jane+help@sub.company.com>", "jane+help@sub.company.com"),
        ("email: o'brien@company.com", "o'brien@company.com"),
        ("test.user@meridian.example.com", "test.user@meridian.example.com"),
    ],
)
def test_valid_addresses(text, found):
    assert find_email(text) == found


@pytest.mark.parametrize(
    "text",
    [
        "jane",
        "jane.company.com",
        "jane@",
        "@company.com",
        "jane@company",
        "jane@@company.com",
        "jane@company..com",
        "jane..doe@company.com",
        ".jane@company.com",
        "jane.@company.com",
        "jane@-company.com",
        "jane@company-.com",
        "jane@company.c",
        "jane@company.com1",
        "jane@company_x.com",
        "jane,doe@company.com",
        "jane@company.com,john@company.com",
        "jane doe at company dot com",
        "jane#doe@company.com",
        "a" * 65 + "@company.com",
    ],
)
def test_invalid_addresses_are_not_accepted_even_in_part(text):
    assert find_email(text) is None


@pytest.mark.parametrize("bad", ["jane@company", "jane,doe@company.com", "jane.company.com"])
def test_the_agent_asks_again_and_creates_nothing(bad):
    chat = Chat()
    chat.say("My monitor is flickering")
    reply = chat.say(bad)
    assert reply.awaiting == "email" and "valid email" in reply.text
    assert chat.tickets.create_calls == 0
    assert chat.say(EMAIL).awaiting == "confirm"


def test_status_check_rejects_a_mistyped_address():
    chat = Chat()
    chat.say("What is the status of my ticket?")
    reply = chat.say("jane@company")
    assert reply.awaiting == "email" and "valid email" in reply.text


def test_a_mistyped_new_address_at_confirmation_is_refused():
    chat = Chat()
    chat.to_confirmation()
    reply = chat.say("change my email to john@company")
    assert "isn't valid" in reply.text and EMAIL in reply.text and reply.awaiting == "confirm"
    chat.say("yes")
    assert chat.tickets.find_by_email(EMAIL)
