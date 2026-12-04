"""Updating an open ticket, and refusing a second ticket for the same request."""

import json

import httpx
import pytest
from test_agent import EMAIL, Chat
from test_jira import adapter as rest_adapter
from test_jira import issue as rest_issue
from test_jira_mcp import Fake
from test_jira_mcp import adapter as mcp_adapter
from test_jira_mcp import ok

from app.agent.drafting import find_duplicate, make_update
from app.agent.nodes.classify import by_rules
from app.llm.port import LLMError, LLMReply
from app.rag.service import only_new
from app.tickets.memory import InMemoryTickets
from app.tickets.port import Ticket, TicketError


class DownLLM:
    def complete_json(self, *args):
        raise LLMError("down")


def seeded(status="Open", summary="My monitor is flickering"):
    tickets = InMemoryTickets()
    tickets.seed("SD-7", EMAIL, summary, status)
    return Chat(tickets=tickets)


# ---------------------------------------------------------------- duplicates


def test_the_same_request_from_the_same_email_is_refused():
    chat = seeded()
    chat.say("My monitor is flickering")
    reply = chat.say(EMAIL)
    assert "can't create this ticket" in reply.text and "SD-7" in reply.text
    assert reply.awaiting == "duplicate" and chat.tickets.create_calls == 0
    assert "no new ticket" in chat.say("no").text and chat.tickets.create_calls == 0


def test_asking_for_a_second_identical_ticket_in_one_chat_is_refused():
    chat = Chat()
    chat.to_confirmation()
    chat.say("yes")
    chat.say("yes")  # anything else
    chat.say("My monitor is flickering")
    reply = chat.say("yes")
    assert reply.awaiting == "duplicate" and chat.tickets.create_calls == 1


@pytest.mark.parametrize("status, email", [("Done", EMAIL), ("Open", "other@company.com")])
def test_a_closed_ticket_or_another_persons_ticket_does_not_block(status, email):
    chat = seeded(status)
    chat.say("My monitor is flickering")
    assert chat.say(email).awaiting == "confirm"


def test_a_duplicate_created_meanwhile_is_still_caught_at_creation():
    chat = Chat()
    chat.to_confirmation()
    chat.tickets.seed("SD-50", EMAIL, "My monitor is flickering", "Open")
    reply = chat.say("yes")
    assert reply.awaiting == "duplicate" and chat.tickets.create_calls == 0


def test_a_retry_after_an_outage_is_not_mistaken_for_a_duplicate():
    chat = Chat(tickets=InMemoryTickets(fail_creates=1))
    chat.to_confirmation()
    assert "unavailable" in chat.say("yes").text
    assert "has been created" in chat.say("try again").text


def test_the_model_may_only_name_a_listed_ticket():
    draft = {"summary": "VPN drops", "description": "VPN drops every hour"}
    tickets = [Ticket("SD-1", "Cannot connect to remote network", "Open", "u")]

    def says(key):
        class Model:
            def complete_json(self, *args):
                return LLMReply({"duplicate_key": key}, "m")

        return Model()

    assert find_duplicate(says("sd-1"), draft, tickets).key == "SD-1"
    assert find_duplicate(says("SD-99"), draft, tickets) is None
    assert find_duplicate(says(""), draft, tickets) is None
    assert find_duplicate(DownLLM(), draft, tickets) is None


# ---------------------------------------------------------------- updating


@pytest.mark.parametrize(
    "text",
    [
        "update my ticket",
        "I want to update my ticket",
        "please add more details to my ticket",
        "change the priority of my ticket HELP-3",
        "Can you edit my existing ticket",
    ],
)
def test_update_requests(text):
    assert by_rules(text).intent == "update_ticket"


@pytest.mark.parametrize(
    "text",
    [
        "any update on my ticket?",
        "What is the status of my ticket?",
        "is there an update on my ticket",
        "raise a ticket to update my laptop",
    ],
)
def test_asking_for_news_is_not_an_update_request(text):
    assert by_rules(text).intent != "update_ticket"


def test_what_the_employee_asked_for():
    assert make_update(DownLLM(), "change priority to high") == {"comment": "", "priority": "High"}
    both = make_update(DownLLM(), "It now fails on Wi-Fi too, set priority to critical")
    assert both["priority"] == "Critical" and "Wi-Fi" in both["comment"]
    assert make_update(DownLLM(), "the screen is high up")["priority"] == ""


def test_update_adds_a_comment_only_after_yes():
    chat = seeded()
    chat.say("update my ticket")
    reply = chat.say(EMAIL)
    assert reply.awaiting == "change" and "SD-7" in reply.text
    reply = chat.say("It also happens on a second screen")
    assert reply.awaiting == "confirm_update" and not chat.tickets.get("SD-7").comments
    reply = chat.say("yes")
    assert "has been updated" in reply.text and reply.awaiting == "more"
    assert "second screen" in chat.tickets.get("SD-7").comments[0].text
    assert chat.tickets.create_calls == 0


def test_update_priority_and_cancel():
    chat = seeded()
    chat.say("update my ticket")
    chat.say(EMAIL)
    chat.say("change priority to high")
    assert "haven't changed anything" in chat.say("no").text
    assert chat.tickets.get("SD-7").priority == ""
    chat.say("update my ticket")
    chat.say("change priority to high")
    chat.say("yes")
    assert chat.tickets.get("SD-7").priority == "High"


def test_choosing_among_several_tickets_and_hiding_closed_ones():
    chat = seeded()
    chat.tickets.seed("SD-8", EMAIL, "Payslip missing", "Open")
    chat.tickets.seed("SD-9", EMAIL, "Old closed thing", "Resolved")
    chat.say("update my ticket")
    reply = chat.say(EMAIL)
    assert "SD-8" in reply.text and "SD-9" not in reply.text
    assert "SD-8" in chat.say("2").text


def test_another_persons_ticket_cannot_be_updated():
    chat = seeded()
    chat.tickets.seed("SD-99", "other@company.com", "Secret", "Open")
    chat.say("update my ticket SD-99")
    reply = chat.say(EMAIL)
    assert "SD-99 under" in reply.text and "SD-7" in reply.text and "Secret" not in reply.text


def test_no_open_ticket_offers_to_create_one():
    chat = Chat()
    chat.say("update my ticket")
    assert chat.say(EMAIL).awaiting == "offer"


def test_a_failed_update_can_be_retried_without_adding_it_twice():
    chat = seeded()
    chat.tickets.fail_updates = 1
    chat.say("update my ticket")
    chat.say(EMAIL)
    chat.say("It still flickers")
    assert "couldn't update" in chat.say("yes").text
    chat.say("try again")
    assert len(chat.tickets.get("SD-7").comments) == 1


def test_the_duplicate_offer_leads_into_an_update():
    chat = seeded()
    chat.say("My monitor is flickering")
    chat.say(EMAIL)
    assert chat.say("yes").awaiting == "change"
    chat.say("It got worse today")
    chat.say("yes")
    assert "worse today" in chat.tickets.get("SD-7").comments[0].text


# ---------------------------------------------------------------- adapters


def test_mcp_comment_is_public_and_not_repeated():
    fake = Fake()
    mcp_adapter(fake).add_comment("HELP-1", "More detail")
    sent = fake.made("addOrEditJiraIssueComment")[0]
    assert sent["jsmCommentType"] == "publicComment" and sent["commentBody"] == "More detail"
    again = Fake(comments=[{"body": "More detail", "jsdPublic": True}])
    mcp_adapter(again).add_comment("HELP-1", "More detail")
    assert again.made("addOrEditJiraIssueComment") == []


def test_mcp_priority_change():
    fake = Fake()
    mcp_adapter(fake).set_priority("HELP-1", "Critical")
    assert fake.made("editJiraIssue")[0]["fields"] == {"priority": {"name": "Highest"}}


def test_mcp_refused_edit_is_an_error():
    def refuse(tool, arguments):
        if tool == "editJiraIssue":
            return True, json.dumps({"error": True, "message": "no permission", "statusCode": 403})
        return ok({})

    with pytest.raises(TicketError):
        mcp_adapter(refuse).set_priority("HELP-1", "Low")


def test_rest_comment_and_priority():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json=rest_issue())
        return httpx.Response(201 if request.method == "POST" else 204, json={})

    jira = rest_adapter(handler)
    jira.add_comment("HELP-1", "x")
    jira.set_priority("HELP-1", "High")
    assert ("POST", "/rest/api/3/issue/HELP-1/comment") in seen
    assert ("PUT", "/rest/api/3/issue/HELP-1") in seen


# ---------------------------------------------------------------- follow-up repeats


def test_repeated_sentences_are_removed_from_a_follow_up():
    told = "You get 8 sick leave days per year. Sick leave cannot be carried forward or encashed."
    answer = (
        "You get 8 sick leave days per year. Sick leave cannot be carried forward or encashed. "
        "It is given pro-rata from your joining date."
    )
    assert only_new(answer, told) == "It is given pro-rata from your joining date."
    assert only_new(told, told) == ""
