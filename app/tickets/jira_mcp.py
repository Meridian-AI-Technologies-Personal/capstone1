"""Jira through Atlassian's hosted MCP server, behind the same ticket interface as the REST adapter.

Only the six tools named below are ever called, with arguments built here. The language model has
no access to MCP tools.

Retries follow the REST adapter: reading is retried on temporary failures. Creating is retried only
when Jira certainly did not process it (rate limit, or the request was never sent). After any other
failure the adapter looks for the ticket by its request label before giving up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

from mcp import ClientSession
from langsmith import traceable
from mcp.client.streamable_http import streamablehttp_client
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.tickets.jira import KEY_PATTERN, PRIORITY_NAMES, email_label, request_label
from app.tickets.mcp_auth import URL, SignInRequired, oauth_provider
from app.tickets.port import Comment, Ticket, TicketDraft, TicketError
from app.tickets.store import TicketStore

log = logging.getLogger(__name__)

SEARCH_TOOL = "searchJiraIssuesUsingJql"
GET_TOOL = "getJiraIssue"
COMMENTS_TOOL = "listJiraIssueComments"
CREATE_TOOL = "createJiraIssue"
COMMENT_TOOL = "addOrEditJiraIssueComment"
EDIT_TOOL = "editJiraIssue"
FIELDS = ["summary", "status", "priority", "created"]


class NotSent(Exception):
    """The tool call never left this computer, or was refused by the rate limit: safe to repeat."""


class Unknown(Exception):
    """Temporary failure after the call was sent: it may or may not have been processed."""


class _Rejected(TicketError):
    """Jira understood the request and refused it, so nothing was changed."""


def _find(error: BaseException, kind: type) -> BaseException | None:
    if isinstance(error, kind):
        return error
    for inner in getattr(error, "exceptions", ()):
        if found := _find(inner, kind):
            return found
    return None


def _find_key(value: object) -> str | None:
    """The new ticket's key, wherever the reply puts it."""
    if isinstance(value, dict):
        key = value.get("key")
        if isinstance(key, str) and KEY_PATTERN.match(key):
            return key
        value = list(value.values())
    if isinstance(value, list):
        return next((k for item in value if (k := _find_key(item))), None)
    return None


def _is_public(comment: dict) -> bool:
    """Fail closed: shown only when Jira positively says the employee may see it.

    Over MCP a public comment usually has no `jsdPublic` flag, only the service desk property
    `sd.public.comment` with `internal: false`. Any sign that it is internal wins.
    """
    internal = [
        (p.get("value") or {}).get("internal")
        for p in comment.get("properties") or []
        if p.get("key") == "sd.public.comment"
    ]
    if comment.get("jsdPublic") is False or any(flag is not False for flag in internal):
        return False
    return comment.get("jsdPublic") is True or bool(internal)


class McpTransport:
    """Open a session, call one tool, close. Returns (is_error, reply text)."""

    def __init__(self, token_file: Path, timeout: float = 20.0) -> None:
        self._token_file = Path(token_file)
        self._timeout = timeout

    def __call__(self, tool: str, arguments: dict) -> tuple[bool, str]:
        if not self._token_file.exists():
            raise TicketError("not signed in to Atlassian: run python scripts/mcp_login.py")
        state = {"sent": False}
        try:
            return asyncio.run(asyncio.wait_for(self._call(tool, arguments, state), self._timeout))
        except Exception as error:
            if signed_out := _find(error, SignInRequired):
                raise TicketError(str(signed_out)) from error
            kind = Unknown if state["sent"] else NotSent
            # Only the error type: messages can echo request details.
            raise kind(type(error).__name__) from error

    async def _call(self, tool: str, arguments: dict, state: dict) -> tuple[bool, str]:
        auth = oauth_provider(self._token_file, interactive=False)
        async with streamablehttp_client(URL, auth=auth, timeout=self._timeout) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                state["sent"] = True
                result = await session.call_tool(tool, arguments)
                text = " ".join(getattr(c, "text", "") for c in result.content)
                return bool(result.isError), text


class McpJiraTickets:
    def __init__(
        self,
        base_url: str,
        project_key: str,
        transport,
        *,
        store: TicketStore | None = None,
        issue_type: str = "Task",
        max_attempts: int = 3,
        wait: object | None = None,
    ) -> None:
        """`transport(tool, arguments)` returns (is_error, text) or raises NotSent / Unknown."""
        if not base_url.startswith("https://") or "your-site" in base_url:
            raise TicketError("Jira is not configured: set JIRA_BASE_URL in .env")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", project_key):
            raise TicketError("JIRA_PROJECT_KEY must look like SD or HELP")
        self._base = base_url.rstrip("/")
        self._project = project_key
        self._transport = transport
        self._issue_type = issue_type
        self._store = store
        self._retry = {
            "stop": stop_after_attempt(max_attempts),
            "wait": wait if wait is not None else wait_exponential(multiplier=1, min=1, max=8),
            "reraise": True,
        }

    # -- tool calls ---------------------------------------------------------------------------

    @traceable(run_type="tool", name="jira (mcp)")
    def _once(self, tool: str, arguments: dict) -> object:
        failed, text = self._transport(tool, {"cloudId": self._base, **arguments})
        try:
            reply = json.loads(text)
        except json.JSONDecodeError:
            reply = None
        if failed or (isinstance(reply, dict) and reply.get("error")):
            details = reply if isinstance(reply, dict) else {}
            status = details.get("statusCode")
            message = str(details.get("message") or text)[:300]
            if status == 429:
                raise NotSent("rate limited")
            if status in (400, 401, 403, 404) or "permission" in message.casefold():
                raise _Rejected(f"Jira rejected the request ({message})")
            raise Unknown(f"tool error {status or ''}".strip())
        if not isinstance(reply, dict):
            raise Unknown("unreadable reply")
        return reply.get("data", reply)

    def _read(self, tool: str, arguments: dict) -> dict:
        retrying = Retrying(retry=retry_if_exception_type((NotSent, Unknown)), **self._retry)
        try:
            return retrying(self._once, tool, arguments)
        except (NotSent, Unknown) as error:
            raise TicketError(f"Jira is unavailable ({error})") from error

    # -- reading ------------------------------------------------------------------------------

    def _ticket(self, issue: dict, comments: tuple[Comment, ...] = ()) -> Ticket:
        fields = issue.get("fields") or {}
        return Ticket(
            key=issue["key"],
            summary=fields.get("summary", ""),
            status=(fields.get("status") or {}).get("name", "Unknown"),
            url=f"{self._base}/browse/{issue['key']}",
            priority=(fields.get("priority") or {}).get("name", ""),
            created=fields.get("created", ""),
            comments=comments,
        )

    def _comments(self, key: str) -> tuple[Comment, ...]:
        data = self._read(
            COMMENTS_TOOL,
            {
                "issueIdOrKey": key,
                "view": "full",
                "expand": "properties",  # says whether a comment is internal
                "orderBy": "-created",
                "maxResults": 20,
            },
        )
        public = [
            Comment(
                author=(c.get("author") or {}).get("displayName", "Support team"),
                text=str(c.get("body") or "").strip(),
                created=c.get("created", ""),
            )
            for c in data.get("comments", [])
            if _is_public(c)
        ]
        return tuple(reversed(public))  # oldest first, as the REST adapter returns them

    def _search(self, label: str) -> list[Ticket]:
        jql = f'project = "{self._project}" AND labels = "{label}" ORDER BY created DESC'
        data = self._read(SEARCH_TOOL, {"jql": jql, "fields": FIELDS, "maxResults": 20})
        return [self._ticket(issue) for issue in data.get("issues", [])]

    def _issue(self, key: str) -> dict:
        if not KEY_PATTERN.match(key):
            raise TicketError("that does not look like a ticket key")
        return self._read(GET_TOOL, {"issueIdOrKey": key, "fields": FIELDS})

    def get(self, key: str) -> Ticket:
        issue = self._issue(key)
        return self._ticket(issue, self._comments(key))

    def find_by_email(self, email: str) -> list[Ticket]:
        found = {t.key: t for t in self._search(email_label(email))}
        for key in self._store.keys_for(email) if self._store else []:
            if key not in found:
                try:
                    found[key] = self._ticket(self._issue(key))
                except TicketError as error:  # deleted ticket: do not fail the whole list
                    log.warning("stored ticket %s could not be read: %s", key, error)
        # The get tool returns no creation date. Such tickets are ones the search has not indexed
        # yet, so they are the newest.
        return sorted(found.values(), key=lambda t: t.created or "9999", reverse=True)

    # -- updating -----------------------------------------------------------------------------

    def _write(self, tool: str, arguments: dict) -> None:
        """Retried only when certainly not processed; otherwise the caller looks first."""
        retrying = Retrying(retry=retry_if_exception_type(NotSent), **self._retry)
        try:
            retrying(self._once, tool, arguments)
        except (NotSent, Unknown) as error:
            raise TicketError(f"Jira did not confirm the update ({error})") from error

    def add_comment(self, key: str, text: str) -> None:
        wanted = " ".join(text.split())
        if any(" ".join(c.text.split()) == wanted for c in self.get(key).comments):
            return  # an earlier attempt did add it
        self._write(
            COMMENT_TOOL,
            {"issueIdOrKey": key, "commentBody": text, "jsmCommentType": "publicComment"},
        )

    def set_priority(self, key: str, priority: str) -> None:
        if not KEY_PATTERN.match(key):
            raise TicketError("that does not look like a ticket key")
        name = PRIORITY_NAMES.get(priority, "Medium")
        self._write(EDIT_TOOL, {"issueIdOrKey": key, "fields": {"priority": {"name": name}}})

    # -- creating -----------------------------------------------------------------------------

    def _existing(self, draft: TicketDraft) -> Ticket | None:
        if self._store and (key := self._store.key_for_request(draft.request_id)):
            return self._ticket(self._issue(key))
        matches = self._search(request_label(draft.request_id))
        return matches[0] if matches else None

    def create(self, draft: TicketDraft) -> Ticket:
        ticket = self._existing(draft) or self._send_new(draft)
        if self._store:
            self._store.record(ticket.key, draft.email, draft.request_id)
        return ticket

    def _send_new(self, draft: TicketDraft) -> Ticket:
        lines = [
            *draft.description.splitlines(),
            f"Raised by: {draft.email}",
            f"Category: {draft.category}",
            f"Priority requested: {draft.priority}",
            "Created by SmartDesk AI",
        ]
        arguments = {
            "projectKey": self._project,
            "issueType": self._issue_type,
            "summary": draft.summary,
            "description": "\n\n".join(line for line in lines if line.strip()),  # markdown
            "labels": [
                email_label(draft.email),
                request_label(draft.request_id),
                f"sd-cat-{draft.category.lower()}",
            ],
            "priority": PRIORITY_NAMES.get(draft.priority, "Medium"),
        }
        retrying = Retrying(retry=retry_if_exception_type(NotSent), **self._retry)
        try:
            try:
                reply = retrying(self._once, CREATE_TOOL, arguments)
            except _Rejected as error:
                if "priority" not in str(error).casefold():
                    raise
                arguments.pop("priority")  # some projects have no priority field
                reply = retrying(self._once, CREATE_TOOL, arguments)
        except NotSent as error:
            raise TicketError(f"Jira is unavailable ({error})") from error
        except Unknown as error:
            return self._recover(draft, str(error))
        key = _find_key(reply)
        if not key:
            return self._recover(draft, "the reply had no ticket key")
        return Ticket(key, draft.summary, "Open", f"{self._base}/browse/{key}", draft.priority)

    def _recover(self, draft: TicketDraft, why: str) -> Ticket:
        """The outcome is unknown: the ticket may exist. Look before reporting failure."""
        matches = self._search(request_label(draft.request_id))
        if matches:
            return matches[0]
        raise TicketError(f"Jira did not confirm the ticket ({why})")
