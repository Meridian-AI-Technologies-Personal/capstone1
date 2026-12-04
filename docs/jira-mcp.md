# Using Jira through MCP

Tickets can go through [Atlassian's hosted MCP server](https://mcp.atlassian.com/v2/mcp) instead of the REST API. There is no server to install or start, and no API token is needed. The default is REST (`JIRA_BACKEND=rest`); MCP is an alternative.

## Set up

1. Set `JIRA_BASE_URL` and `JIRA_PROJECT_KEY`, and set `JIRA_BACKEND=mcp`.
2. Sign in once. A browser opens for approval, then one ticket is read as a check:

   ```bash
   python scripts/mcp_login.py HELP-1    # use a ticket key that exists in your project
   ```

3. Run `python scripts/chat.py`.

Port 8765 must be free during sign-in.

## What it does and does not do

- The sign-in asks only for account details, staying signed in, and Jira read, search and write.
- The login is saved in `data/mcp_oauth.json` (git-ignored; never share it) and renews itself. If renewal fails, run the sign-in again.
- The agent calls six tools: `createJiraIssue`, `searchJiraIssuesUsingJql`, `getJiraIssue`, `listJiraIssueComments`, `addOrEditJiraIssueComment` and `editJiraIssue`. The language model has no access to them.
- Comments are shown only when Jira says they are public. Internal and unmarked comments stay hidden.
