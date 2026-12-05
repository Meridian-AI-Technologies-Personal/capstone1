# Deploying to Azure App Service (Web App for Containers)

The app runs as one container. It holds no secrets: at start-up it signs in with a managed identity and reads them from Key Vault (see [operations.md](operations.md)). The vector index, saved conversations, ticket records and caches live in your existing Postgres and Redis.

```
GitHub Actions "deploy"
  -> az acr build   (image built inside Azure)
  -> Web App        (B2 plan: 2 cores, 3.5 GB, always on, web sockets on, public HTTPS link)
        |-- managed identity -> Key Vault (Secrets User) -> all settings
        |-- Postgres (pgvector index, conversations, tickets)
        |-- Redis (cache, rate limits)
        `-- OpenAI, Jira (REST)
```

Everything is created in `smartdesk-rg`, next to the vault, Postgres and Redis. The deployment only adds resources (it never deletes any), and **teardown deletes only the app's own resources by name** (web app, plan, registry, identity), never the group.

## One-time setup

1. **Sign-in for GitHub** (the same app registration as the CI tests): in Microsoft Entra ID, add a federated credential for this repository, branch `main`. Choose the scenario **Other issuer** (issuer `https://token.actions.githubusercontent.com`, audience `api://AzureADTokenExchange`) with the explicit subject `repo:<owner>@<owner id>/<repo>@<repo id>:ref:refs/heads/main`: newer GitHub accounts put numeric IDs in the subject. If sign-in fails with AADSTS700213, the failed run's log prints the exact subject to use. Give it, on the subscription, **Contributor** and **User Access Administrator** (the deployment creates role assignments), or **Owner** on a personal subscription.
2. **Repository variables:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `KEY_VAULT_URL`. Optional: `KEY_VAULT_RESOURCE_GROUP` (default `smartdesk-rg`) and `AZURE_LOCATION` (default `eastus2`).
3. **Vector index in Postgres:** run `make build-kb` once from your machine (it needs the vault or `.env`). The container only reads it.
4. **Vault contents:** `JIRA-BASE-URL`, `JIRA-USER-EMAIL`, `JIRA-API-TOKEN`, `JIRA-PROJECT-KEY`, `OPENAI-API-KEY`, `DATABASE-URL`, `REDIS-URL`. The deployment sets `JIRA_BACKEND=rest`, because the browser sign-in of the MCP backend cannot run in a container.
5. **Network access:** the container must be allowed through the Postgres and Redis firewalls, and through the vault's if it has one. For a demo, allow Azure services on Postgres and Redis.

## Deploy and remove

- **Actions > deploy > Run workflow.** It creates the group, registry, identity and plan, builds the image, starts the web app, waits for HTTP 200 and prints the link in the run summary. About 8 to 12 minutes the first time.
- **Actions > teardown > Run workflow**, typing `delete-app`. This deletes the web app, plan, registry and identity, and leaves everything else in `smartdesk-rg`.

## Cost

The App Service plan is billed per hour while it exists, running or not (stopping the app does not stop the charge; deleting the plan does). A Linux B2 plan is roughly 0.07 USD an hour (about 1.70 USD a day, 55 USD a month) and the registry is about 5 USD a month. A 15-minute demo followed by a teardown costs well under 1 USD. These are estimates; check the Azure pricing page for your region. A new subscription may have no quota for B-series plans in a region: if the deployment says so, pick another region with `AZURE_LOCATION` or request quota.

## Troubleshooting

- `az webapp log tail -g smartdesk-rg -n <site name>` (the site name is in the deployment output `siteName`; turn on container logging first with `az webapp log config -g smartdesk-rg -n <site name> --docker-container-logging filesystem`).
- Page loads but answers fail: the vault role takes a minute or two to apply; also check the Postgres firewall.
- First start is slow (a few minutes): the container loads the models; the setting allows up to 10 minutes.
- First reply is slow: the reranker model loads on first use.
