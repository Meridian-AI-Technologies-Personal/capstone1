"""Sign in to Atlassian's MCP server in the browser, then read one ticket. Creates nothing.

The login is saved to MCP_TOKEN_PATH (default data/mcp_oauth.json). Delete that file to sign out.

Usage:  python scripts/mcp_login.py            reads <project>-1
        python scripts/mcp_login.py HELP-7
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import streamablehttp_client  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.tickets.mcp_auth import URL, oauth_provider  # noqa: E402


def masked(text: str) -> str:
    """Hide addresses and people's identities in anything printed."""
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>", text)
    return re.sub(
        r'("(displayName|accountId|account_id|publicName)"\s*:\s*)"[^"]*"', r'\1"<hidden>"', text
    )


async def run(key: str, site: str, token_file: Path) -> int:
    auth = oauth_provider(token_file, interactive=True)
    async with streamablehttp_client(URL, auth=auth, timeout=30) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("Signed in.")
            failed = 0
            for name, args in (
                ("getJiraIssue", {"cloudId": site, "issueIdOrKey": key}),
                ("listJiraIssueComments", {"cloudId": site, "issueIdOrKey": key, "view": "full"}),
                (
                    "searchJiraIssuesUsingJql",
                    {"cloudId": site, "jql": f'key = "{key}"', "maxResults": 1},
                ),
            ):
                result = await session.call_tool(name, args)
                text = " ".join(getattr(c, "text", "") for c in result.content)
                failed += bool(result.isError)
                print(f"\n== {name}: {'FAILED' if result.isError else 'ok'}\n{masked(text)[:2500]}")
            return 1 if failed else 0


def causes(error: BaseException) -> list[str]:
    if isinstance(error, BaseExceptionGroup):
        return [line for inner in error.exceptions for line in causes(inner)]
    return [f"{type(error).__name__}: {masked(str(error))[:400]}"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    key = sys.argv[1] if len(sys.argv) > 1 else f"{settings.jira_project_key}-1"
    try:
        site = settings.jira_base_url.rstrip("/")
        return asyncio.run(run(key, site, settings.mcp_token_path))
    except Exception as error:
        print("ERROR:\n  " + "\n  ".join(causes(error)))
        return 2


if __name__ == "__main__":
    sys.exit(main())
