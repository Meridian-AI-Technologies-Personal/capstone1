# SmartDesk AI

A first-line IT and HR help desk agent for a fictional company, Meridian Technologies. It answers employee questions from a curated knowledge base, offers a Jira ticket when it cannot give a confirmed answer, creates the ticket only after an explicit "yes", and reports ticket status by email address. Requirements and measured results against them are in [PRD.md](PRD.md); the architecture is described in [docs/architecture.md](docs/architecture.md).

- **Grounded answers.** Hybrid search (dense, keyword, reranker). Code checks that every quote, number and link in an answer appears in the cited sources.
- **Escalation.** Weak retrieval, an unconfirmed answer or a model failure leads to a ticket offer, not a guess.
- **Tickets.** Create, check status, update and duplicate refusal on Jira, with confirmation enforced in code.
- **Interfaces.** Web chat (Chainlit) and terminal. Conversation flows are in [docs/sample-conversations.md](docs/sample-conversations.md).

## Demo

**[Watch the 5-minute demo on Loom](https://www.loom.com/share/05e8b520ec1646d2abf57eb94fd339f5)**: the architecture, then a live walkthrough of answers with sources, escalation to Jira tickets, ticket status, and the Azure deployment.

## Quick start

Requirements: Python 3.11 or later and an OpenAI API key. A Jira Cloud project is needed only for live tickets.

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"             # includes PyTorch for the reranker; takes a few minutes
cp .env.example .env                # Windows PowerShell: Copy-Item .env.example .env
# edit .env: set OPENAI_API_KEY

python scripts/build_kb.py          # build the search indexes from kb/raw
python scripts/chat.py --practice   # terminal chat; tickets stay in memory, nothing goes to Jira
```

The first question downloads the reranker model (about 90 MB).

**Web chat:**

```bash
python -m chainlit run app/ui/chainlit_app.py     # then open http://localhost:8000
```

Set `SMARTDESK_PRACTICE=1` first to keep tickets in memory. The chat has no login, so it listens only on this computer. Do not expose it to a network.

**Live Jira tickets.** Set `JIRA_BASE_URL`, `JIRA_USER_EMAIL`, `JIRA_API_TOKEN` and `JIRA_PROJECT_KEY` in `.env`, then:

```bash
python scripts/check_jira.py        # read-only check of credentials, project and issue type
python scripts/chat.py              # creates and reads real tickets
```

Jira can also be reached through Atlassian's hosted MCP server with a browser sign-in and no token: see [docs/jira-mcp.md](docs/jira-mcp.md).

## Configuration

Only `OPENAI_API_KEY` is required. Everything else has a default. The full list is in [docs/configuration.md](docs/configuration.md); the settings most people change are:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | | Chat models and embeddings (required) |
| `JIRA_BACKEND` | `rest` | `rest` (API token) or `mcp` (browser sign-in) |
| `JIRA_PROJECT_KEY` | `SD` | Project that receives tickets |
| `LLM_MODEL` / `LLM_FALLBACK_MODEL` | `gpt-4.1-mini` / `gpt-4o-mini` | Primary model and the one used if it fails |
| `DATABASE_URL`, `REDIS_URL` | blank | Optional Postgres and Redis; blank uses local files and memory |
| `KEY_VAULT_URL` | blank | Optional Azure Key Vault that supplies the secrets instead of `.env` ([how](docs/operations.md)) |
| `DAILY_TOKEN_LIMIT` | `500000` | Model tokens per day; 0 means no limit |

## Architecture

![SmartDesk AI at a glance: how a message travels from the employee through the web chat, guardrails and agent to the answer search or Jira, with Postgres, Redis and Key Vault behind it](docs/images/architecture-sketch.svg)

The detailed view, with every component and its local fallback:

```mermaid
flowchart LR
    U["Employee"] --> WEB["Web chat (Chainlit)"]
    U --> CLI["Terminal chat"]
    WEB --> GR
    CLI --> GR["Guardrails in code<br/>sensitive topics, rate limit,<br/>secret removal, rule-change block"]
    GR --> AG["LangGraph agent<br/>state machine and interrupts"]

    AG -->|question| SVC["Answer service<br/>retrieve, gate, answer, verify"]
    AG -->|classify and draft| LLM["LLM client<br/>retry, fallback model,<br/>daily token limit"]
    AG -->|create and read| TKT["Ticket interface"]

    SVC --> VEC[("Vector index<br/>pgvector in Postgres,<br/>local ChromaDB fallback")]
    SVC --> BM[("BM25 index")]
    SVC --> RR["Cross-encoder reranker<br/>(local model)"]
    SVC --> LLM

    AG --> PG[("Postgres, or SQLite files<br/>conversations, ticket records,<br/>token log, embedding cache")]
    AG --> RED[("Redis, or memory<br/>answer and routing cache,<br/>rate limits, token count")]
    SVC --> RED
    TKT --> PG

    VEC -.->|embeddings| OAI["OpenAI API"]
    LLM --> OAI
    TKT -->|JIRA_BACKEND=rest| JIRA["Jira Cloud REST API"]
    TKT -->|JIRA_BACKEND=mcp| MCP["Atlassian MCP server<br/>(hosted, OAuth)"]
    MCP --> JIRA
    AG -.->|traces, emails masked| LS["LangSmith (optional)"]

    KB["kb/raw/*.md"] -->|scripts/build_kb.py| VEC
    KB -->|scripts/build_kb.py| BM
```

Postgres and Redis are optional. Without them the app keeps conversations and ticket records in SQLite files, the vector index in ChromaDB and the caches in memory, and it falls back the same way if a configured service is unreachable.

<details>
<summary>Agent graph (conversation flow)</summary>

```mermaid
flowchart TD
    START(["User message"]) --> GUARD["Input checks in code<br/>sensitive topics first, then rate limit,<br/>secrets, rule-changing text, length"]
    GUARD -->|self-harm, harassment or misconduct| SENSITIVE["sensitive<br/>fixed reply with the right contact,<br/>pending question dropped"]
    SENSITIVE --> END
    GUARD --> ROUTE{"route<br/>classify intent"}
    ROUTE -->|model finds a sensitive matter| SENSITIVE

    ROUTE -->|greeting, out of scope, ambiguous| SMALL["smalltalk<br/>fixed replies"]
    ROUTE -->|question or problem| ANSWER["answer<br/>retrieve, gate, generate, verify"]
    ROUTE -->|create ticket| ISSUE["ask_issue"]
    ROUTE -->|ticket status| EMAIL["collect_email"]

    ANSWER -->|confirmed| END(["Reply with sources"])
    ANSWER -->|not confirmed| OFFER{{"offer<br/>pause for the user"}}
    OFFER -->|yes| ISSUE
    OFFER -->|no| END

    ISSUE --> EMAIL
    EMAIL -->|for a new ticket| DRAFT["draft<br/>summary, description,<br/>category, priority"]
    DRAFT --> CONFIRM{{"confirm<br/>pause for the user"}}
    CONFIRM -->|edit| CONFIRM
    CONFIRM -->|no| END
    CONFIRM -->|yes| CREATE["create"]
    CREATE -->|success: ID and link| MORE{{"anything_else<br/>yes or no"}}
    MORE -->|no| END
    MORE -->|yes or new question| ROUTE
    CREATE -->|Jira unavailable: draft kept| CONFIRM

    EMAIL -->|for status| FETCH["fetch_tickets"]
    FETCH -->|none| OFFER
    FETCH -->|one| MORE
    ROUTE -->|update ticket| EMAIL
    ANSWER -.->|"tell me more" on the next turn| MOREINFO["more_info<br/>unused sections only"]
    MOREINFO -->|nothing new| OFFER
    DRAFT -->|same request already open| DUP{{"duplicate<br/>add to it instead?"}}
    DUP -->|yes| CHANGE{{"ask_change<br/>pause for the user"}}
    DUP -->|no| END
    EMAIL -->|for an update| CHANGE
    CHANGE --> CONFIRMU{{"confirm_update<br/>pause for the user"}}
    CONFIRMU -->|yes| APPLY["apply_update"]
    CONFIRMU -->|no| END
    APPLY --> MORE
    FETCH -->|several| SELECT{{"select<br/>pause for the user"}}
    SELECT --> MORE
```

</details>

## How it works

**Knowledge base.** 35 Markdown documents and 331 question-and-answer entries across IT, HR, Onboarding and Payroll for Meridian Technologies, a fictional 500-employee company. Public datasets seed part of it and the rest is LLM-written; sources are in [kb/README.md](kb/README.md). [kb/gaps.yaml](kb/gaps.yaml) lists 12 topics left out on purpose so escalation can be tested.

**Chunking.** Documents are split on headings, so a rule stays with its section. Each FAQ entry is one chunk, so a question and its answer are retrieved together. Long sections (over about 450 tokens) are split with about 12% overlap, and every chunk begins with its document title and section. IDs are deterministic, so rebuilding never creates duplicates. The result is 519 chunks.

**Retrieval.** Dense search (`text-embedding-3-small`) and BM25 each return candidates, reciprocal rank fusion merges them, and a cross-encoder reranks the top 20. If the embedding service is down, search falls back to BM25 and is flagged as degraded.

**Escalation.** A ticket is offered when retrieval returns nothing, when both the rerank score and the vector similarity are weak, when the model says the sources do not answer the question, when a quote, number, link or address in the answer cannot be found in the cited sources, or when no model can be reached.

**Tickets.** Employees are not Jira users, so each ticket carries a label made from a hash of the email address, and a local record covers the delay before a new ticket appears in Jira search. Creation is retried only when Jira certainly did not receive it. Internal service desk notes are never shown to the employee.

Safeguards (secret removal, rate limit, sensitive matters, caching), optional Postgres and Redis, token cost control and tracing are described in [docs/operations.md](docs/operations.md).

## Testing and evaluation

```bash
pytest                               # all tests; the model-dependent ones skip if the model is unavailable
python scripts/run_scenarios.py      # 15 scripted conversations (calls the model; no Jira)
python scripts/run_eval.py           # retrieval comparison (calls OpenAI)
python scripts/eval_answers.py       # answer and escalation evaluation (calls OpenAI)
python scripts/eval_faithfulness.py  # faithfulness and relevance
```

Without an OpenAI key and a built index, 8 live retrieval tests are skipped, and 5 Postgres tests are skipped unless `TEST_DATABASE_URL` points at a server where you can create databases. The skip reasons are printed at the end of the run. `make test`, `make lint` and other shortcuts are in the [Makefile](Makefile). Results measured on 4 December 2026, once with local storage (ChromaDB, SQLite files, in-memory cache) and once with Azure Postgres (pgvector) and Redis. The reports in [docs/eval/](docs/eval/) are from the Azure run.

| Metric | Target | Local | Azure |
|---|---|---|---|
| Hit@5, full retrieval pipeline | at least 0.90 | 0.976 | 0.976 |
| MRR, full retrieval pipeline | at least 0.75 | 0.893 | 0.893 |
| Unanswerable questions given a ticket offer | at least 95% | 100% (31 of 31) | 100% (31 of 31) |
| Answerable questions answered | | 97.4% (151 of 155) | 96.8% (150 of 155) |
| Golden questions with every required fact, by meaning | | 100% (71 of 71) | 100% (71 of 71) |
| Faithfulness (judged by a model) | at least 0.90 | 0.985 | 0.984 |
| Scripted conversations | | 15 of 15 | 15 of 15 |
| Answer time, median and p95 | p95 under 5 s | 2.9 s and 5.3 s | 4.2 s and 7.6 s |
| Test coverage | at least 80% | 88% | |

Answers are the same either way; the cloud database is slower because each search is a round trip from the machine running the evaluation to a distant data centre. The 95% interval for the 31 of 31 is 89.0% to 100%.

Hybrid search does not beat dense search on this knowledge base. The 83 retrieval questions and the 31 unanswerable questions were written alongside the system, and faithfulness is judged by a model from the same provider, so treat the figures as estimates. Details are in [docs/eval/](docs/eval/); the weak spots are listed under Limitations.

## Project structure

```text
app/
  agent/      conversation graph, state, prompts, nodes
  rag/        chunking, indexes, retrieval, reranking, confidence gate, answering
  tickets/    ticket interface, Jira adapters (REST, MCP), practice adapter, email record
  llm/        model interface, retries, fallback
  core/       settings, guardrails, Postgres and Redis access, token meter, tracing
  ui/         web chat and terminal chat
kb/           documents, deliberate gaps, evaluation sets
scripts/      build, chat, checks and evaluation
tests/        unit, integration and end-to-end tests
docs/         configuration, operations, evaluation reports, sample conversations
```

## Limitations

- No login, as the brief allows: anyone who knows an email address can see that employee's tickets. Do not expose the chat to a network.
- Saved conversations are unencrypted and never deleted automatically.
- Questions, retrieved text and ticket drafts are sent to OpenAI. Check your data policy before using real documents.
- Four answerable questions still go to a ticket (two weak retrieval matches, one answer that needs a total the sources do not give, one misquote). This is safe but not ideal.
- Answers can take longer than the 5 s target: p95 is 5.3 s with local storage and 7.6 s against a cloud database in another region.
- Only 31 questions test unanswerable queries, so "31 of 31" has a wide interval (89.0% to 100%).
- The helpline numbers in `app/agent/sensitive.py` are for India and must be verified before real use.
- Not built: IT and HR sub-agents, and memory of facts about a person across separate chats.

## License

For educational capstone use.
