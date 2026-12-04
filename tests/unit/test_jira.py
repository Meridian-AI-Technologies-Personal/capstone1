"""The Jira adapter against a fake Jira (httpx mock transport). Nothing goes over the network."""

import json

import httpx
import pytest

from app.tickets.jira import JiraTickets, email_label, from_adf, to_adf
from app.tickets.port import TicketDraft, TicketError
from app.tickets.store import TicketStore

DRAFT = TicketDraft(
    "jane@company.com", "Monitor flickering", "It flickers.", "IT", "Critical", "req123"
)


def issue(key="HELP-1", comments=()):
    return {
        "key": key,
        "fields": {
            "summary": "Monitor flickering",
            "status": {"name": "Open"},
            "priority": {"name": "High"},
            "created": "2026-11-28",
            "comment": {"comments": list(comments)},
        },
    }


class FakeJira:
    def __init__(self, post=None, search=None):
        self.requests, self.post_results = [], list(post or [])
        self.search_results = list(search or [])

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "POST":
            result = (
                self.post_results.pop(0)
                if self.post_results
                else httpx.Response(201, json={"key": "HELP-1"})
            )
            if isinstance(result, Exception):
                raise result
            return result
        if request.url.path.endswith("/search/jql"):
            found = self.search_results.pop(0) if self.search_results else []
            return httpx.Response(200, json={"issues": found})
        return httpx.Response(200, json=issue(request.url.path.rsplit("/", 1)[-1]))

    @property
    def posts(self):
        return [r for r in self.requests if r.method == "POST"]


def adapter(fake, store=None):
    client = httpx.Client(base_url="https://x.atlassian.net", transport=httpx.MockTransport(fake))
    return JiraTickets(
        "https://x.atlassian.net",
        "me@company.com",
        "token",
        "HELP",
        client=client,
        store=store,
        wait=lambda *_: 0,
    )


@pytest.mark.parametrize(
    "url, email, token",
    [
        ("", "a@b.com", "t"),
        ("https://your-site.atlassian.net", "a@b.com", "t"),
        ("https://x.atlassian.net", "", "t"),
        ("https://x.atlassian.net", "a@b.com", ""),
        ("http://x.atlassian.net", "a@b.com", "t"),
    ],
)
def test_missing_or_insecure_configuration_is_refused(url, email, token):
    with pytest.raises(TicketError):
        JiraTickets(url, email, token, "HELP")


def test_create_sends_the_fields_and_returns_key_and_link():
    fake = FakeJira()
    ticket = adapter(fake).create(DRAFT)
    assert ticket.key == "HELP-1" and ticket.url == "https://x.atlassian.net/browse/HELP-1"
    fields = json.loads(fake.posts[0].content)["fields"]
    assert fields["project"] == {"key": "HELP"} and fields["priority"] == {"name": "Highest"}
    assert email_label(DRAFT.email) in fields["labels"] and "sd-req-req123" in fields["labels"]
    assert DRAFT.email in from_adf(fields["description"])
    assert all(DRAFT.email not in label for label in fields["labels"])


def test_a_ticket_already_made_for_this_draft_is_not_made_again(tmp_path):
    fake = FakeJira()
    jira = adapter(fake, TicketStore(tmp_path / "t.db"))
    jira.create(DRAFT)
    jira.create(DRAFT)
    assert len(fake.posts) == 1


def test_a_timeout_after_sending_looks_for_the_ticket_instead_of_posting_again():
    fake = FakeJira(post=[httpx.ReadTimeout("slow")], search=[[], [issue("HELP-7")]])
    assert adapter(fake).create(DRAFT).key == "HELP-7"
    assert len(fake.posts) == 1


def test_an_unconfirmed_creation_that_cannot_be_found_is_an_error_and_is_not_reposted():
    fake = FakeJira(post=[httpx.Response(503)])
    with pytest.raises(TicketError, match="did not confirm"):
        adapter(fake).create(DRAFT)
    assert len(fake.posts) == 1


def test_connection_failures_and_rate_limits_are_retried():
    fake = FakeJira(
        post=[
            httpx.ConnectError("no route"),
            httpx.Response(429),
            httpx.Response(201, json={"key": "HELP-2"}),
        ]
    )
    assert adapter(fake).create(DRAFT).key == "HELP-2" and len(fake.posts) == 3


def test_a_project_without_a_priority_field_still_gets_the_ticket():
    fake = FakeJira(post=[httpx.Response(400, json={"errors": {"priority": "cannot be set"}})])
    assert adapter(fake).create(DRAFT).key == "HELP-1"
    assert "priority" not in json.loads(fake.posts[1].content)["fields"]


def test_bad_credentials_give_a_helpful_error_without_the_token():
    fake = FakeJira(post=[httpx.Response(401, json={})])
    with pytest.raises(TicketError) as caught:
        adapter(fake).create(DRAFT)
    assert "JIRA_API_TOKEN" in str(caught.value) and "token" not in str(caught.value).replace(
        "JIRA_API_TOKEN", ""
    )


def test_search_uses_the_hashed_label_not_the_email():
    fake = FakeJira(search=[[issue()]])
    assert adapter(fake).find_by_email("Jane@Company.com")[0].status == "Open"
    jql = fake.requests[0].url.params["jql"]
    assert email_label("jane@company.com") in jql and "company.com" not in jql


def test_a_new_ticket_shows_even_before_the_search_index_has_it(tmp_path):
    store = TicketStore(tmp_path / "t.db")
    store.record("HELP-9", "jane@company.com", "r")
    assert [t.key for t in adapter(FakeJira(), store).find_by_email("jane@company.com")] == [
        "HELP-9"
    ]


def test_internal_notes_are_never_shown():
    public = {
        "author": {"displayName": "Agent"},
        "body": to_adf("Replacement ordered"),
        "jsdPublic": True,
    }
    internal = {
        "author": {"displayName": "Agent"},
        "body": to_adf("internal gossip"),
        "jsdPublic": False,
    }

    def handler(request):
        return httpx.Response(200, json=issue(comments=[public, internal]))

    ticket = adapter(handler).get("HELP-1")
    assert [c.text for c in ticket.comments] == ["Replacement ordered"]


@pytest.mark.parametrize("key", ["../myself", "HELP-1/../2", "abc", ""])
def test_a_malformed_key_never_reaches_jira(key):
    fake = FakeJira()
    with pytest.raises(TicketError):
        adapter(fake).get(key)
    assert fake.requests == []


def test_reading_is_retried_then_reported():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    with pytest.raises(TicketError, match="unavailable"):
        adapter(handler).get("HELP-1")
    assert len(calls) == 3
