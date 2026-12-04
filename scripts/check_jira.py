"""Read-only check of the Jira settings: who you are, the project and its issue types. Creates nothing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.factory import open_jira  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.tickets.port import TicketError  # noqa: E402


def main() -> int:
    settings = get_settings()
    try:
        jira = open_jira(settings)
        me = jira._get("/rest/api/3/myself", {})
        print(f"Signed in as: {me.get('displayName')}")
        project = jira._get(f"/rest/api/3/project/{settings.jira_project_key}", {})
        types = [t["name"] for t in project.get("issueTypes", []) if not t.get("subtask")]
        print(f"Project: {project.get('key')} - {project.get('name')}")
        print(f"Issue types: {', '.join(types)}")
        if settings.jira_issue_type not in types:
            print(
                f"PROBLEM: JIRA_ISSUE_TYPE is '{settings.jira_issue_type}'. Set it to one of the types above in .env."
            )
            return 1
    except TicketError as error:
        print(f"ERROR: {error}")
        return 2
    print("Jira settings look good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
