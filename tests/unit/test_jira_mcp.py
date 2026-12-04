"""The MCP Jira adapter against a fake transport. Nothing goes over the network."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from app.tickets.jira import email_label
from app.tickets.jira_mcp import McpJiraTickets, McpTransport, NotSent, Unknown
from app.tickets.mcp_auth import SCOPES, limit_scopes
from app.tickets.port import TicketDraft, TicketError
from app.tickets.store import TicketStore

DRAFT = TicketDraft(
    "jane@company.com", "Monitor flickering", "It flickers.", "IT", "Critical", "req123"
)


def ok(data):
    return False, json.dumps({"data": data})


def error(message, status=None):
    return True, json.dumps({"error": True, "message": message, "statusCode": status})


def issue(key="HELP-1"):
    fields = {
        "summary": "Monitor flickering",
        "status": {"name": "Open"},
        "priority": {"name": "High"},
        "created": "2026-11-28",
    }
    return {"key": key, "fields": fields}


class Fake:
    def __init__(self, create=None, search=None, comments=None):
        self.calls = []
        self.create = list(create or [])
        self.search = list(search or [])
        self.comments = comments or []

    def __call__(self, tool, arguments):
        self.calls.append((tool, dict(arguments)))
        if tool == "createJiraIssue":
            result = self.create.pop(0) if self.create else ok({"key": "HELP-1"})
        elif tool == "searchJiraIssuesUsingJql":
            result = ok({"issues": self.search.pop(0) if self.search else []})
        elif tool == "listJiraIssueComments":
            result = ok({"comments": self.comments})
        else:
            result = ok(issue(arguments["issueIdOrKey"]))
        if isinstance(result, Exception):
            raise result
        return result

    def made(self, tool="createJiraIssue"):
        return [args for name, args in self.calls if name == tool]


def adapter(fake, store=None):
    return McpJiraTickets("https://x.atlassian.net", "HELP", fake, store=store, wait=lambda *_: 0)


def test_create_sends_the_fields_and_returns_key_and_link():
    fake = Fake()
    ticket = adapter(fake).create(DRAFT)
    assert ticket.key == "HELP-1" and ticket.url == "https://x.atlassian.net/browse/HELP-1"
    sent = fake.made()[0]
    assert sent["projectKey"] == "HELP" and sent["priority"] == "Highest"
    assert email_label(DRAFT.email) in sent["labels"] and "sd-req-req123" in sent["labels"]
    assert DRAFT.email in sent["description"]
    assert all(DRAFT.email not in label for label in sent["labels"])


def test_a_ticket_already_made_for_this_draft_is_not_made_again(tmp_path):
    fake = Fake()
    jira = adapter(fake, TicketStore(tmp_path / "t.db"))
    jira.create(DRAFT)
    jira.create(DRAFT)
    assert len(fake.made()) == 1


@pytest.mark.parametrize(
    "failure", [Unknown("ReadTimeout"), error("boom", 503), error("odd"), ok({})]
)
def test_an_unclear_result_looks_for_the_ticket_instead_of_creating_again(failure):
    fake = Fake(create=[failure], search=[[], [issue("HELP-7")]])
    assert adapter(fake).create(DRAFT).key == "HELP-7"
    assert len(fake.made()) == 1


def test_an_unclear_result_that_cannot_be_found_is_an_error_and_is_not_repeated():
    fake = Fake(create=[Unknown("ReadTimeout")])
    with pytest.raises(TicketError, match="did not confirm"):
        adapter(fake).create(DRAFT)
    assert len(fake.made()) == 1


def test_unsent_requests_and_rate_limits_are_retried():
    fake = Fake(create=[NotSent("ConnectError"), error("slow down", 429), ok({"key": "HELP-2"})])
    assert adapter(fake).create(DRAFT).key == "HELP-2" and len(fake.made()) == 3


def test_a_project_without_a_priority_field_still_gets_the_ticket():
    fake = Fake(create=[error("Field priority cannot be set", 400)])
    assert adapter(fake).create(DRAFT).key == "HELP-1"
    assert "priority" not in fake.made()[1]


def test_a_refusal_is_reported_without_retrying():
    fake = Fake(create=[error("no permission", 403)])
    with pytest.raises(TicketError, match="rejected"):
        adapter(fake).create(DRAFT)
    assert len(fake.made()) == 1


def test_only_comments_explicitly_marked_public_are_shown():
    def comment(text, **extra):
        return {"author": {"displayName": "Agent"}, "body": text, **extra}

    fake = Fake(
        comments=[
            comment("second", jsdPublic=True),
            comment("internal", jsdPublic=False),
            comment("unmarked"),
            comment("first", jsdPublic=True),
        ]
    )
    assert [c.text for c in adapter(fake).get("HELP-1").comments] == ["first", "second"]


def test_search_uses_the_hashed_label_not_the_email():
    fake = Fake(search=[[issue()]])
    assert adapter(fake).find_by_email("Jane@Company.com")[0].status == "Open"
    jql = fake.calls[0][1]["jql"]
    assert email_label("jane@company.com") in jql and "company.com" not in jql


def test_a_new_ticket_shows_even_before_the_search_index_has_it(tmp_path):
    store = TicketStore(tmp_path / "t.db")
    store.record("HELP-9", "jane@company.com", "r")
    found = adapter(Fake(), store).find_by_email("jane@company.com")
    assert [t.key for t in found] == ["HELP-9"]


def test_a_ticket_without_a_creation_date_is_listed_first(tmp_path):
    store = TicketStore(tmp_path / "t.db")
    store.record("HELP-9", "jane@company.com", "r")

    def transport(tool, arguments):
        if tool == "searchJiraIssuesUsingJql":
            return ok({"issues": [issue("HELP-1")]})
        return ok({"key": "HELP-9", "fields": {"summary": "New"}})

    found = adapter(transport, store).find_by_email("jane@company.com")
    assert [t.key for t in found] == ["HELP-9", "HELP-1"]


@pytest.mark.parametrize("key", ["../myself", "HELP-1/../2", "abc", ""])
def test_a_malformed_key_never_reaches_jira(key):
    fake = Fake()
    with pytest.raises(TicketError):
        adapter(fake).get(key)
    assert fake.calls == []


def test_reading_is_retried_then_reported():
    calls = []

    def down(tool, arguments):
        calls.append(tool)
        raise NotSent("ConnectError")

    with pytest.raises(TicketError, match="unavailable"):
        adapter(down).find_by_email("jane@company.com")
    assert len(calls) == 3


def test_without_a_saved_login_the_user_is_told_how_to_sign_in(tmp_path):
    with pytest.raises(TicketError, match="mcp_login"):
        McpTransport(tmp_path / "none.json")("getJiraIssue", {})


def test_sign_in_asks_only_for_the_scopes_tickets_need():
    url = limit_scopes("https://auth.example/authorize?client_id=c&scope=delete%3Ajira+x&state=s")
    query = parse_qs(urlsplit(url).query)
    assert query["scope"] == [SCOPES] and query["state"] == ["s"]
    assert "delete" not in SCOPES and "manage" not in SCOPES


def _marked(text, internal=None, **extra):
    comment = {"author": {"displayName": "Agent"}, "body": text, **extra}
    if internal is not None:
        comment["properties"] = [{"key": "sd.public.comment", "value": {"internal": internal}}]
    return comment


def test_a_public_comment_marked_only_by_its_property_is_shown():
    # The shapes the live server returned on 30 November 2026.
    fake = Fake(
        comments=[
            _marked("internal note", internal=True, jsdPublic=False),
            _marked("public reply", internal=False),
        ]
    )
    assert [c.text for c in adapter(fake).get("HELP-1").comments] == ["public reply"]
    assert fake.made("listJiraIssueComments")[0]["expand"] == "properties"


@pytest.mark.parametrize(
    "comment",
    [
        _marked("a", internal=True),
        _marked("b", internal=False, jsdPublic=False),
        _marked("c", internal=True, jsdPublic=True),
        _marked("d", internal="false"),
        _marked("e", properties=[{"key": "other", "value": {"internal": False}}]),
        _marked("f", properties=[{"key": "sd.public.comment", "value": None}]),
    ],
)
def test_any_doubt_keeps_a_comment_hidden(comment):
    assert adapter(Fake(comments=[comment])).get("HELP-1").comments == ()
