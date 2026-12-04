"""Browser sign-in (OAuth) for Atlassian's hosted MCP server, with the login saved to one file.

The file holds access tokens, so it is git-ignored and must never be shared. Delete it to sign out.
"""

from __future__ import annotations

import asyncio
import json
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)

URL = "https://mcp.atlassian.com/v2/mcp"
CALLBACK_PORT = 8765
CALLBACK_PATH = "/callback"
SIGN_IN_SECONDS = 300
# Only what the ticket features use: no delete or manage rights, no other Atlassian products.
SCOPES = (
    "read:me read:account offline_access "
    "read:jira:agent-interface search:jira:agent-interface write:jira:agent-interface"
)


class SignInRequired(RuntimeError):
    """The saved login is missing or no longer works, and no browser may be opened."""


def limit_scopes(url: str) -> str:
    """The MCP library asks for every scope the server offers; ask only for ours."""
    parts = urlsplit(url)
    query = {k: v[0] for k, v in parse_qs(parts.query).items()} | {"scope": SCOPES}
    return urlunsplit(parts._replace(query=urlencode(query)))


class FileTokenStorage:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def _read(self) -> dict:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write(self, key: str, value: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = self._read() | {key: value}
        self._path.write_text(json.dumps(data), encoding="utf-8")

    async def get_tokens(self) -> OAuthToken | None:
        value = self._read().get("tokens")
        return OAuthToken.model_validate(value) if value else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._write("tokens", tokens.model_dump(mode="json", exclude_none=True))
        expires = time.time() + tokens.expires_in if tokens.expires_in else None
        self._write("expires_at", expires)

    def expires_at(self) -> float | None:
        return self._read().get("expires_at")

    def set_server(
        self, resource: ProtectedResourceMetadata | None, auth: OAuthMetadata | None
    ) -> None:
        if resource:
            self._write("resource", resource.model_dump(mode="json", exclude_none=True))
        if auth:
            self._write("auth_server", auth.model_dump(mode="json", exclude_none=True))

    def server(self) -> tuple[ProtectedResourceMetadata | None, OAuthMetadata | None]:
        data = self._read()
        resource, auth = data.get("resource"), data.get("auth_server")
        return (
            ProtectedResourceMetadata.model_validate(resource) if resource else None,
            OAuthMetadata.model_validate(auth) if auth else None,
        )

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        value = self._read().get("client")
        return OAuthClientInformationFull.model_validate(value) if value else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._write("client", client_info.model_dump(mode="json", exclude_none=True))


def _wait_for_callback() -> tuple[str, str | None]:
    """Serve this computer only, until the browser comes back with the sign-in code."""
    result: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            if parts.path != CALLBACK_PATH or not ({"code", "error"} & query.keys()):
                self.send_response(404)
                self.end_headers()
                return
            result.update(query)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"You can close this tab and return to SmartDesk.")

        def log_message(self, *args) -> None:  # the request line contains the sign-in code
            pass

    with HTTPServer(("127.0.0.1", CALLBACK_PORT), Handler) as server:
        server.timeout = 1
        for _ in range(SIGN_IN_SECONDS):
            server.handle_request()
            if result:
                break
    if "code" not in result:
        raise RuntimeError(f"sign-in did not finish: {result.get('error', 'timed out')}")
    return result["code"], result.get("state")


class _SavedLoginProvider(OAuthClientProvider):
    """Also restores the expiry time and server addresses, so a restart can renew the login
    quietly instead of sending the user back to the browser."""

    async def _initialize(self) -> None:
        await super()._initialize()
        storage = self.context.storage
        self.context.token_expiry_time = storage.expires_at()
        resource, auth = storage.server()
        self.context.protected_resource_metadata = resource
        self.context.oauth_metadata = auth

    async def _handle_token_response(self, response) -> None:
        await super()._handle_token_response(response)
        self.context.storage.set_server(
            self.context.protected_resource_metadata, self.context.oauth_metadata
        )


def oauth_provider(token_file: Path, *, interactive: bool) -> OAuthClientProvider:
    """`interactive=False` never opens a browser: it fails if the saved login no longer works."""

    async def redirect(url: str) -> None:
        if not interactive:
            raise SignInRequired("not signed in to Atlassian: run python scripts/mcp_login.py")
        url = limit_scopes(url)
        print(f"Approve access in your browser. If it did not open, visit:\n{url}\n", flush=True)
        webbrowser.open(url)

    async def callback() -> tuple[str, str | None]:
        return await asyncio.to_thread(_wait_for_callback)

    metadata = OAuthClientMetadata(
        client_name="SmartDesk AI",
        redirect_uris=[f"http://localhost:{CALLBACK_PORT}{CALLBACK_PATH}"],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    return _SavedLoginProvider(
        URL,
        metadata,
        FileTokenStorage(token_file),
        redirect_handler=redirect,
        callback_handler=callback,
    )
