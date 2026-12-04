"""Jira Cloud REST adapter (API v3) with timeouts, safe retries and duplicate protection.

Employees are not Jira users, so a ticket is linked to its employee by a label made from a hash of
their email address (the address itself is written in the description). Labels give an exact search
with no user text inside the query.

Retries: reading is retried on timeouts, rate limits and server errors. Creating is retried only
when Jira certainly did not process it (rate limit, or the connection never opened). After any
other failure the adapter looks for the ticket by its request label before giving up, and the next
attempt for the same draft looks again before creating.
"""

from __future__ import annotations

import hashlib
import logging
import re

import httpx
from langsmith import traceable
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.tickets.port import Comment, Ticket, TicketDraft, TicketError
from app.tickets.store import TicketStore

log = logging.getLogger(__name__)

PRIORITY_NAMES = {"Low": "Low", "Medium": "Medium", "High": "High", "Critical": "Highest"}
FIELDS = "summary,status,priority,created"
KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*-\d+$")


class _Transient(Exception):
    """Worth another try."""


def email_label(email: str) -> str:
    return "sd-email-" + hashlib.sha256(email.strip().casefold().encode("utf-8")).hexdigest()[:20]


def request_label(request_id: str) -> str:
    return "sd-req-" + re.sub(r"[^A-Za-z0-9-]", "", request_id)[:40]


def to_adf(text: str) -> dict:
    """Plain text as Atlassian Document Format: one paragraph per non-empty line."""
    paragraphs = [
        {"type": "paragraph", "content": [{"type": "text", "text": line}]}
        for line in text.splitlines()
        if line.strip()
    ]
    return {
        "type": "doc",
        "version": 1,
        "content": paragraphs or [{"type": "paragraph", "content": []}],
    }


def from_adf(node: object) -> str:
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    if node.get("type") == "text":
        return node.get("text", "")
    inner = "".join(from_adf(child) for child in node.get("content", []))
    return inner + ("\n" if node.get("type") in ("paragraph", "heading", "listItem") else "")


class JiraTickets:
    def __init__(
        self,
        base_url: str,
        user_email: str,
        api_token: str,
        project_key: str,
        *,
        store: TicketStore | None = None,
        issue_type: str = "Task",
        client: httpx.Client | None = None,
        max_attempts: int = 3,
        wait: object | None = None,
    ) -> None:
        missing = [
            name
            for name, value in (
                ("JIRA_BASE_URL", base_url),
                ("JIRA_USER_EMAIL", user_email),
                ("JIRA_API_TOKEN", api_token),
                ("JIRA_PROJECT_KEY", project_key),
            )
            if not value.strip() or "your-site" in value
        ]
        if missing:
            raise TicketError(f"Jira is not configured: set {', '.join(missing)} in .env")
        if not base_url.startswith("https://"):
            raise TicketError("JIRA_BASE_URL must start with https://")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", project_key):
            raise TicketError("JIRA_PROJECT_KEY must look like SD or HELP")
        self._base = base_url.rstrip("/")
        self._project = project_key
        self._issue_type = issue_type
        self._store = store
        self._client = client or httpx.Client(
            base_url=self._base,
            auth=(user_email, api_token),
            timeout=15.0,
            headers={"Accept": "application/json"},
        )
        self._retry = {
            "stop": stop_after_attempt(max_attempts),
            "wait": wait if wait is not None else wait_exponential(multiplier=1, min=1, max=8),
            "reraise": True,
        }

    # -- HTTP -------------------------------------------------------------------------------

    @traceable(run_type="tool", name="jira (rest)", process_outputs=lambda r: {"result": str(r)})
    def _send(self, method: str, url: str, **kwargs) -> httpx.Response:
        try:
            response = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as error:
            raise _Transient(type(error).__name__) from error
        if response.status_code == 429 or response.status_code >= 500:
            raise _Transient(f"HTTP {response.status_code}")
        return response

    def _get(self, url: str, params: dict) -> dict:
        retrying = Retrying(retry=retry_if_exception_type(_Transient), **self._retry)
        try:
            response = retrying(self._send, "GET", url, params=params)
        except _Transient as error:
            raise TicketError(f"Jira is unavailable ({error})") from error
        if response.status_code != 200:
            raise TicketError(self._explain(response))
        return response.json()

    @staticmethod
    def _explain(response: httpx.Response) -> str:
        hints = {
            401: "check JIRA_USER_EMAIL and JIRA_API_TOKEN",
            403: "this account lacks permission in the project",
            404: "check JIRA_BASE_URL, the project key or the ticket key",
        }
        try:
            body = response.json()
            detail = "; ".join(
                [
                    *body.get("errorMessages", []),
                    *(f"{k}: {v}" for k, v in body.get("errors", {}).items()),
                ]
            )
        except (ValueError, AttributeError):
            detail = ""
        return f"Jira rejected the request (HTTP {response.status_code}) {hints.get(response.status_code, detail)}".strip()

    # -- reading ----------------------------------------------------------------------------

    def _ticket(self, issue: dict) -> Ticket:
        fields = issue.get("fields", {})
        comments = tuple(
            Comment(
                author=(c.get("author") or {}).get("displayName", "Support team"),
                text=from_adf(c.get("body")).strip(),
                created=c.get("created", ""),
            )
            for c in (fields.get("comment") or {}).get("comments", [])
            if c.get("jsdPublic", True)  # never show internal service-desk notes to the employee
        )
        return Ticket(
            key=issue["key"],
            summary=fields.get("summary", ""),
            status=(fields.get("status") or {}).get("name", "Unknown"),
            url=f"{self._base}/browse/{issue['key']}",
            priority=(fields.get("priority") or {}).get("name", ""),
            created=fields.get("created", ""),
            comments=comments,
        )

    def _search(self, label: str) -> list[Ticket]:
        jql = f'project = "{self._project}" AND labels = "{label}" ORDER BY created DESC'
        data = self._get("/rest/api/3/search/jql", {"jql": jql, "fields": FIELDS, "maxResults": 20})
        return [self._ticket(issue) for issue in data.get("issues", [])]

    def get(self, key: str) -> Ticket:
        if not KEY_PATTERN.match(key):
            raise TicketError("that does not look like a ticket key")
        return self._ticket(self._get(f"/rest/api/3/issue/{key}", {"fields": FIELDS + ",comment"}))

    def find_by_email(self, email: str) -> list[Ticket]:
        found = {t.key: t for t in self._search(email_label(email))}
        for key in self._store.keys_for(email) if self._store else []:
            if key not in found:
                try:
                    found[key] = self.get(key)
                except TicketError as error:  # deleted ticket: do not fail the whole list
                    log.warning("stored ticket %s could not be read: %s", key, error)
        return sorted(found.values(), key=lambda t: t.created, reverse=True)

    # -- updating ---------------------------------------------------------------------------

    def _write(self, method: str, url: str, body: dict) -> None:
        """One attempt: after a failure the caller looks before repeating anything."""
        try:
            response = self._client.request(method, url, json=body)
        except httpx.HTTPError as error:
            raise TicketError(
                f"Jira did not confirm the update ({type(error).__name__})"
            ) from error
        if response.status_code not in (200, 201, 204):
            raise TicketError(self._explain(response))

    def add_comment(self, key: str, text: str) -> None:
        if any(c.text == text for c in self.get(key).comments):
            return  # an earlier attempt did add it
        self._write("POST", f"/rest/api/3/issue/{key}/comment", {"body": to_adf(text)})

    def set_priority(self, key: str, priority: str) -> None:
        if not KEY_PATTERN.match(key):
            raise TicketError("that does not look like a ticket key")
        name = PRIORITY_NAMES.get(priority, "Medium")
        self._write("PUT", f"/rest/api/3/issue/{key}", {"fields": {"priority": {"name": name}}})

    # -- creating ---------------------------------------------------------------------------

    def _existing(self, draft: TicketDraft) -> Ticket | None:
        if self._store and (key := self._store.key_for_request(draft.request_id)):
            return self.get(key)
        matches = self._search(request_label(draft.request_id))
        return matches[0] if matches else None

    def create(self, draft: TicketDraft) -> Ticket:
        ticket = self._existing(draft)
        if ticket is None:
            ticket = self._post(draft)
        if self._store:
            self._store.record(ticket.key, draft.email, draft.request_id)
        return ticket

    def _post(self, draft: TicketDraft) -> Ticket:
        fields = {
            "project": {"key": self._project},
            "issuetype": {"name": self._issue_type},
            "summary": draft.summary,
            "description": to_adf(
                f"{draft.description}\n\nRaised by: {draft.email}\nCategory: {draft.category}\n"
                f"Priority requested: {draft.priority}\nCreated by SmartDesk AI"
            ),
            "labels": [
                email_label(draft.email),
                request_label(draft.request_id),
                f"sd-cat-{draft.category.lower()}",
            ],
            "priority": {"name": PRIORITY_NAMES.get(draft.priority, "Medium")},
        }
        response = self._post_once(fields, draft)
        if isinstance(response, Ticket):
            return response
        if response.status_code == 400 and "priority" in response.text:
            fields.pop(
                "priority"
            )  # some project types have no priority field; it is in the description
            response = self._post_once(fields, draft)
            if isinstance(response, Ticket):
                return response
        if response.status_code != 201:
            raise TicketError(self._explain(response))
        key = response.json()["key"]
        return Ticket(key, draft.summary, "Open", f"{self._base}/browse/{key}", draft.priority)

    def _post_once(self, fields: dict, draft: TicketDraft) -> httpx.Response | Ticket:
        def attempt() -> httpx.Response:
            try:
                response = self._client.post("/rest/api/3/issue", json={"fields": fields})
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                raise _Transient(
                    type(error).__name__
                ) from error  # never reached Jira: safe to repeat
            if response.status_code == 429:
                raise _Transient("HTTP 429")
            return response

        try:
            response = Retrying(retry=retry_if_exception_type(_Transient), **self._retry)(attempt)
        except _Transient as error:
            raise TicketError(f"Jira is unavailable ({error})") from error
        except httpx.HTTPError as error:
            return self._recover(draft, type(error).__name__)
        if response.status_code >= 500:
            return self._recover(draft, f"HTTP {response.status_code}")
        return response

    def _recover(self, draft: TicketDraft, why: str) -> Ticket:
        """The outcome is unknown: the ticket may exist. Look before reporting failure."""
        matches = self._search(request_label(draft.request_id))
        if matches:
            return matches[0]
        raise TicketError(f"Jira did not confirm the ticket ({why})")
