# Configuration

Settings are read from the environment and from `.env` (git-ignored). Copy `.env.example` to `.env` and fill in what you need. A blank value uses the default.

## Required

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Chat models and embeddings |

For live tickets, also set the Jira variables below. Without them, run in practice mode (`python scripts/chat.py --practice`), where tickets stay in memory.

## Jira

| Variable | Default | Description |
|---|---|---|
| `JIRA_BACKEND` | `rest` | `rest` (API token) or `mcp` (browser sign-in, see [jira-mcp.md](jira-mcp.md)) |
| `JIRA_BASE_URL` | | For example `https://your-site.atlassian.net` |
| `JIRA_USER_EMAIL` | | Account that owns the API token (`rest`) |
| `JIRA_API_TOKEN` | | Jira API token (`rest`) |
| `JIRA_PROJECT_KEY` | `SD` | Project that receives tickets |
| `JIRA_ISSUE_TYPE` | `Task` | Issue type to create |
| `MCP_TOKEN_PATH` | `data/mcp_oauth.json` | Saved MCP login (`mcp`) |

## Models and search

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `gpt-4.1-mini` | Primary chat model |
| `LLM_FALLBACK_MODEL` | `gpt-4o-mini` | Used when the primary model fails |
| `LLM_TIMEOUT_SECONDS` | `20` | Timeout for each model request |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_BATCH_SIZE` | `100` | Texts per embedding request when building the index |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker |
| `RERANK_CANDIDATES` | `20` | Candidates the reranker scores |
| `CONFIDENCE_RERANK_LOW`, `CONFIDENCE_RERANK_HIGH`, `CONFIDENCE_DENSE_LOW`, `CONFIDENCE_DENSE_HIGH` | Calibrated | Escalation thresholds (see `scripts/calibrate_confidence.py`) |

## Storage and services (all optional)

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | | Postgres connection string. Blank uses local SQLite files and ChromaDB |
| `REDIS_URL` | | Redis connection string. Blank uses memory |
| `CHROMA_PATH` | `.chroma` | Local vector index folder |
| `CHROMA_COLLECTION` | `smartdesk_kb` | Local ChromaDB collection name |
| `BM25_PATH` | `.bm25` | Keyword index folder |
| `EMBEDDING_CACHE_PATH` | `data/embedding_cache` | Cached embeddings |
| `SQLITE_PATH` | `data/smartdesk.db` | Email-to-ticket record |
| `PERSIST_CONVERSATIONS` | `true` | Keep conversations across restarts |
| `CHECKPOINT_PATH` | `data/checkpoints.db` | Where local conversations are kept |

## Azure Key Vault (optional)

| Variable | Default | Description |
|---|---|---|
| `KEY_VAULT_URL` | | For example `https://my-vault.vault.azure.net/`. When set, settings stored in the vault are used instead of `.env` (see [operations.md](operations.md)) |
| `KEY_VAULT_INTERACTIVE` | `false` | `true` to sign in through a browser when no other Azure credential is found; the sign-in is remembered, so the browser opens once |
| `AZURE_TENANT_ID` | | The directory that owns the vault (`contoso.onmicrosoft.com` or its ID). Needed for the browser sign-in with a personal Microsoft account or a guest user, which otherwise fails with "user account does not exist in tenant" |

## Guardrails, cost and tracing

| Variable | Default | Description |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `20` | Messages per conversation per minute; 0 turns it off |
| `ANSWER_CACHE_SIZE` | `256` | Answers kept in memory; 0 turns caching off |
| `ANSWER_CACHE_TTL_SECONDS` | `3600` | How long a cached answer is used |
| `DAILY_TOKEN_LIMIT` | `500000` | Model tokens per day; 0 means no limit |
| `LANGSMITH_TRACING` | `false` | Record traces in LangSmith |
| `LANGSMITH_API_KEY` | | LangSmith key |
| `LANGSMITH_PROJECT` | `smartdesk` | LangSmith project name |
| `LANGSMITH_ENDPOINT`, `LANGSMITH_WORKSPACE_ID` | | For a regional server or a key that needs a workspace |
