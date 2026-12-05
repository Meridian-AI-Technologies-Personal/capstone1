# Operations: safeguards, caching, storage, cost and troubleshooting

## Guardrails

Guardrails run in code ([app/core/safety.py](../app/core/safety.py)), before a message reaches a model or a ticket.

| Guardrail | What it does |
|---|---|
| Input limits | Rejects empty messages and messages over 2000 characters; removes hidden control characters |
| Secrets | Removes passwords, one-time codes, access keys, card numbers, Aadhaar numbers and PANs, and tells the user |
| Rule changes | Refuses obvious attempts to override instructions or reveal them |
| Rate limit | 20 messages a minute per conversation |
| Logs | Masks email addresses and secrets |
| Answers | Quotes, numbers, links and addresses must appear in the cited sources |
| Writes | No ticket is created or changed without confirmation; only the user's own tickets can be changed; duplicates are refused |

These pattern checks catch common cases, not every one.

**Sensitive matters.** A first-hand statement about self-harm or crisis, harassment, or misconduct gets the right contact instead of a knowledge-base answer or a ticket. Anything in progress is set aside and the message is not added to a ticket. Policy questions are answered as usual. Clear statements are matched in code and are neither stored nor sent to a model; other wordings are recognised by the message classifier. Neither catches everything. The helpline numbers in [app/agent/sensitive.py](../app/agent/sensitive.py) are for India and must be verified before real use.

## Caching

Confirmed answers are kept in memory for an hour, so a repeated question skips search and answer generation ([app/rag/cache.py](../app/rag/cache.py)). Only the same question matches, apart from case, punctuation and a polite opening. Look-alike questions are not matched, to avoid serving the wrong policy. Failed, unconfirmed and follow-up answers are not cached. Embeddings are also cached.

With Redis configured, the answer cache, the routing of opening messages and the rate limits are shared between app copies and survive a restart. Keys are hashed, and a message containing an email address is never cached.

## Secrets in Azure Key Vault

Instead of keeping secrets in `.env`, store them in an Azure Key Vault and set only `KEY_VAULT_URL`. Install the extra packages with `pip install -e ".[azure]"`.

- **Names:** a setting is read from the secret named like its variable with hyphens: `OPENAI-API-KEY`, `JIRA-API-TOKEN`, `DATABASE-URL`, `REDIS-URL`, `LANGSMITH-API-KEY`, and any other setting in [configuration.md](configuration.md). Key Vault names cannot contain underscores.
- **Precedence, highest first:** real environment variables, Key Vault, `.env`, defaults.
- **Access:** give the identity that runs the app the **Key Vault Secrets User** role on the vault (the vault must use Azure role-based access). The app signs in with Azure's default credential chain: a managed or workload identity when hosted, a signed-in Azure CLI or Visual Studio Code, or service principal variables. For a first local run, set `KEY_VAULT_INTERACTIVE=true` for a browser sign-in (the browser opens once; the sign-in is remembered). If you sign in with a personal Microsoft account or as a guest user, also set `AZURE_TENANT_ID` to the directory that owns the vault, or Azure rejects the account with "does not exist in tenant".
- **No `.env` needed.** `.env` is git-ignored and need not exist. The one setting that cannot come from the vault is `KEY_VAULT_URL` itself, so set it as a real environment variable (in your shell profile, the Helm values or the pipeline).
- **Loading the secrets:** `python scripts/import_env_to_keyvault.py` lists what in your `.env` would become secrets (names only), and `--apply` writes them (it needs the **Key Vault Secrets Officer** role). It skips blank values and `*_PATH` settings, which describe one machine; use `--skip NAME` for others, such as `JIRA_BACKEND` if your local file says `mcp` but the hosted app should use `rest`.
- **If the vault cannot be reached,** the app logs a warning (never the address, account or any value) and carries on with the environment and `.env`.
- **Check:** `python scripts/check_keyvault.py` lists which secrets match a setting and which expected ones are missing. It never prints a value.
- **Tests:** with `KEY_VAULT_URL` set, the tests that need real services (live retrieval and the Postgres tests) read `OPENAI-API-KEY` and `DATABASE-URL` from the vault; without it they skip.

### Running the tests in GitHub Actions

The workflow in `.github/workflows/ci.yml` signs in to Azure with OpenID Connect (no stored password), then the tests read their keys from the vault, so the real-service tests run. One-time setup:

1. In Microsoft Entra ID, create an app registration and add a **federated credential** (scenario: GitHub Actions) for this repository and the `main` branch (and `pull_request` if wanted).
2. Give that app the **Key Vault Secrets User** role on the vault.
3. Allow the runner to reach the services. The vault and the Postgres server have firewalls: add the runner's access (for Postgres, a firewall rule for GitHub-hosted runners, or use a self-hosted runner).
4. In the repository, add these **variables**: `AZURE_CLIENT_ID` (the app's client ID), `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` and `KEY_VAULT_URL`.

Without the variables the sign-in is skipped and the real-service tests skip themselves.

## Optional shared services

Set `DATABASE_URL` (Postgres) to keep conversations, ticket records, the token log, the embedding cache and the vector index there (pgvector). Set `REDIS_URL` for caches and counters. Leave them blank to use local files and memory. If a configured service cannot be reached, the app logs a warning and uses the local equivalent, and search falls back to keywords if the vector database is down.

- `python scripts/check_azure.py` tests both connections without printing addresses or keys.
- Run `python -m scripts.build_kb` once to load the knowledge base. It also keeps the local ChromaDB index, which the app uses if Postgres has no index or cannot be reached.
- On Azure, allow the `vector` extension under the server parameter `azure.extensions`.
- Conversations in Postgres are stored unmasked, so protect the database as you would the chat itself.

## Saved conversations

Locally, conversations are stored in `data/checkpoints.db` (git-ignored, unencrypted), so a pending ticket survives a restart. A web chat resumes when the same browser tab reconnects; in the terminal use `--resume <id>`. Practice conversations are not saved. Delete the file to forget everything.

## Token cost

Every model call is logged with its tokens and estimated cost (`python scripts/usage_report.py`). `DAILY_TOKEN_LIMIT` (default 500,000) stops paid calls for the rest of the day; the assistant then offers a ticket instead of answering. Prices in [app/core/usage.py](../app/core/usage.py) are list prices at the time of writing.

## LangSmith tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to record each turn: graph steps, retrieval scores, model calls with tokens, Jira calls and timings. Email addresses and secrets are masked before sending; names and other text are not. LangSmith is a hosted service, so check your data policy first. If your account is on a regional server, also set `LANGSMITH_ENDPOINT`.

## Troubleshooting

- **"Index not built":** run `python scripts/build_kb.py`.
- **Jira 401 or 403:** `JIRA_USER_EMAIL` must own the token and have access to the project.
- **Jira 404:** check `JIRA_BASE_URL` and `JIRA_PROJECT_KEY` with `python scripts/check_jira.py`.
- **A ticket made by hand in Jira does not appear:** the agent finds tickets it created, using the email label and its local record.
- **Too many or too few escalations:** rerun `python scripts/calibrate_confidence.py` and update the `CONFIDENCE_*` values.
- **Postgres or Redis not used:** run `python scripts/check_azure.py`; the usual causes are a firewall that does not allow your IP, a wrong password or key, and the `vector` extension not being allowed.

