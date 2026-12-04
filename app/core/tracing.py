"""LangSmith tracing, with email addresses and secrets masked before anything is sent.

Tracing is off unless LANGSMITH_TRACING is true and a key is set. LangSmith is a hosted service:
questions, retrieved text, answers and ticket text are sent to it. People's names are not masked.

Only work done inside `Tracer.turn()` is traced, and always through the masking client, so a trace
can never leave unmasked.
"""

from __future__ import annotations

import contextlib
import logging
import os

from langsmith import Client, tracing_context
from langsmith.anonymizer import create_anonymizer

from app.core.logging import mask

log = logging.getLogger(__name__)


def masking_client(api_key: str, endpoint: str = "", workspace_id: str = "") -> Client:
    return Client(
        api_key=api_key,
        api_url=endpoint or None,
        workspace_id=workspace_id or None,
        anonymizer=create_anonymizer(lambda text, path: mask(text), max_depth=40),
    )


class Tracer:
    def __init__(self, client: Client | None = None, project: str = "smartdesk") -> None:
        self._client, self._project = client, project

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def turn(self, thread_id: str):
        """Trace one user message. `thread_id` groups the turns of a conversation."""
        if self._client is None:
            return tracing_context(enabled=False)
        return tracing_context(
            enabled=True,
            client=self._client,
            project_name=self._project,
            metadata={"thread_id": thread_id},
        )

    def flush(self) -> None:
        """Send anything still queued; used before a short-lived program exits."""
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.flush()


def open_tracer(settings) -> Tracer:
    # A program that loads .env into the environment (Chainlit does) would otherwise switch on the
    # libraries' own tracing, which does not mask. Only the masking client below may send traces.
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    key = settings.langsmith_api_key.get_secret_value()
    if not (settings.langsmith_tracing and key):
        return Tracer()
    client = masking_client(key, settings.langsmith_endpoint, settings.langsmith_workspace_id)
    return Tracer(client, settings.langsmith_project)
