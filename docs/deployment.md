# Deploying to Azure Container Apps

The app runs as one container. It holds no secrets: at start-up it signs in with a managed identity and reads them from Key Vault (see [operations.md](operations.md)). The vector index, saved conversations, ticket records and caches live in your existing Postgres and Redis.

```
GitHub Actions "deploy"
  -> az acr build   (image built inside Azure)
  -> Container App  (1 vCPU, 2 GiB, one copy always running, public HTTPS link)
        |-- managed identity -> Key Vault (Secrets User) -> all settings
        |-- Postgres (pgvector index, conversations, tickets)
        |-- Redis (cache, rate limits)
        `-- OpenAI, Jira (REST)
```

Everything is created in `smartdesk-rg`, next to the vault, Postgres and Redis. The deployment only adds resources (it never deletes any), and **teardown deletes only the app's own resources by name** (container app, environment, log workspace, registry, identity), never the group.

## One-time setup

1. **Sign-in for GitHub** (the same app registration as the CI tests): in Microsoft Entra ID, add a federated credential for this repository, branch `main`. Choose the scenario **Other issuer** (issuer `https://token.actions.githubusercontent.com`, audience `api://AzureADTokenExchange`) with the explicit subject `repo:<owner>@<owner id>/<repo>@<repo id>:ref:refs/heads/main`: newer GitHub accounts put numeric IDs in the subject. If sign-in fails with AADSTS700213, the failed run's log prints the exact subject to use. Give it, on the subscription, **Contributor** and **User Access Administrator** (the deployment creates role assignments), or **Owner** on a personal subscription.
2. **Repository variables:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `KEY_VAULT_URL`. Optional: `KEY_VAULT_RESOURCE_GROUP` (default `smartdesk-rg`) and `AZURE_LOCATION` (default `eastus2`).
3. **Vector index in Postgres:** run `make build-kb` once from your machine (it needs the vault or `.env`). The container only reads it.
4. **Vault contents:** `JIRA-BASE-URL`, `JIRA-USER-EMAIL`, `JIRA-API-TOKEN`, `JIRA-PROJECT-KEY`, `OPENAI-API-KEY`, `DATABASE-URL`, `REDIS-URL`. The deployment sets `JIRA_BACKEND=rest`, because the browser sign-in of the MCP backend cannot run in a container.
5. **Network access:** the container must be allowed through the Postgres and Redis firewalls, and through the vault's if it has one. For a demo, allow Azure services on Postgres and Redis.

## Deploy and remove

- **Actions > deploy > Run workflow.** It creates the registry, identity and environment, builds the image, starts the container app, waits for HTTP 200 and prints the link in the run summary. About 8 to 12 minutes the first time.
- **Actions > teardown > Run workflow**, typing `delete-app`. This deletes the container app, environment, log workspace, registry and identity, and leaves everything else in `smartdesk-rg`.

## Cost

Container Apps bills per second for the resources a running copy uses. One copy that is always running (1 vCPU, 2 GiB) is roughly 2 to 3 USD a day, and the registry is about 5 USD a month while it exists. A short demo followed by a teardown costs well under 1 USD. These are estimates; check the Azure pricing page for your region. To save money between demos, run teardown, or set `minReplicas` to 0 in `infra/main.bicep` (the first message after idle is then slow while the models load).

## Troubleshooting

- `az containerapp logs show -n smartdesk-ai -g smartdesk-rg --follow`
- Page loads but answers fail: the vault role takes a minute or two to apply; also check the Postgres firewall.
- First start is slow: the container loads the models before it answers.
- First reply is slow: the reranker model loads on first use.
