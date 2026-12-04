# PRD: SmartDesk AI (IT & HR Operations Agent)

**Owner:** Rahil Shaikh | **Status:** Built; measured results are in `docs/eval/` and summarised in section 4 | **Architecture:** A (single-agent state machine, modular monolith)

## 1. Problem & Goal
IT and HR teams are swamped by repetitive questions already answered in internal docs. SmartDesk AI is a first-line conversational agent that (1) answers from a curated knowledge base (KB) without hallucinating, (2) escalates to a Jira ticket, with explicit user confirmation, when it cannot answer, and (3) reports ticket status by employee email.

**Users:** Employees (primary). IT/HR agents (receive tickets with enough context that no follow-up is needed).

## 2. Functional Requirements
| ID | Requirement | Acceptance criterion |
|---|---|---|
| F1 | KB covering IT, HR, Onboarding, Payroll | 40+ entries, 4 domains, 8-10 documented deliberate gaps |
| F2 | Hybrid retrieval (dense + BM25 + reranker) | Published ablation against dense, BM25 and plain hybrid, overall and by query style, with confidence intervals; gains and losses both reported |
| F3 | Grounded answers with citations | Answers only from retrieved context; sources shown |
| F4 | Escalation logic | Anything unsure becomes a ticket offer: no chunks, weak retrieval scores, or the LLM cannot positively confirm the answer is in the retrieved text (including errors). Creation still needs explicit confirmation |
| F5 | Ticket creation | Collects email, summary, description (mandatory); category, priority (inferred/asked) |
| F6 | Human-in-the-loop | Summary shown; ticket created only after explicit "yes"; edits loop back |
| F7 | Post-creation feedback | Ticket ID and URL returned |
| F8 | Ticket status | Lookup by email; list multiple, user selects; show status and latest comments; clear "none found" message |
| F9 | Session & routing | Email asked once per session; greetings, small talk, out-of-scope, ambiguous input handled |
| F10 | Ticket update and duplicates | An open ticket under the employee's email can be updated (comment, priority) after confirmation; a request that matches an open ticket from the same email is refused with that ticket's ID |
| F11 | Follow-ups | "Tell me more" adds only points not already given; when nothing new can be confirmed it says so and offers a ticket |
| F12 | Sensitive matters | A report of self-harm, harassment or misconduct gets a fixed reply naming the right person or helpline, is not stored as a ticket, and is never turned away by a limit |
| F13 | Closing question | After a ticket is created, shown or updated, the agent asks whether there is anything else; "no" ends the chat |

## 3. Non-Functional Goals
| Area | Target |
|---|---|
| Grounding | Faithfulness >= 0.90; >= 95% of gap queries escalate or decline; 0 fabricated policies |
| Retrieval | Full pipeline: Recall@5 >= 0.90, MRR >= 0.75 on the chunk-labelled retrieval benchmark (80+ queries) |
| Latency | KB answer p95 < 5 s; ticket create p95 < 4 s (answers are returned whole, not streamed) |
| Reliability | LLM: 3 retries with backoff, then fallback model, then polite message. Jira outage: polite message, draft preserved |
| Safety | Ticket creation impossible without stored confirmation (enforced in graph code, not by prompt). Prompt injection in user text or KB chunks cannot trigger tools |
| Security & privacy | Secrets only via env vars; secrets typed in chat are removed before use; emails masked in logs and traces; per-conversation rate limit; rule-changing text blocked; input validation |
| Cost | Every model call logged with tokens and estimated cost; a daily token limit (default 500,000) after which the agent offers tickets instead of answers |
| Observability | Per-turn trace in LangSmith (optional): route, retrieval scores, model calls with tokens, Jira calls, timings |
| Quality | Unit and integration tests; CI runs lint and tests. Evaluation thresholds are checked by running the scripts, not gated in CI |
| Portability | Clone to running in under 10 minutes (`.env.example`, `make` targets) |

## 4. Success Metrics
Eval suite meets all NFR targets; all three sample flows (brief section 8) reproduce end to end against live Jira; marking-rubric self-assessment at "Excellent" on every row.

**Measured against the targets (4 December 2026, local storage; details in `docs/eval/` and the README):**

| Target | Result | Met? |
|---|---|---|
| Recall@5 at least 0.90 | 0.976 | Yes |
| MRR at least 0.75 | 0.893 | Yes |
| At least 95% of gap queries escalate | 31 of 31 (95% interval 89.0% to 100%) | Yes, on a small set |
| Faithfulness at least 0.90 | 0.985 over 152 answers (judged by a model) | Yes |
| KB answer p95 under 5 s | 5.3 s with local storage (median 2.9 s); 7.6 s against the cloud database from a laptop (median 4.2 s) | **No** |
| Test coverage at least 80% | 88% | Yes |
| Three sample flows end to end against live Jira | Reproduced live (create, duplicate refusal, update, status); 15 of 15 scripted conversations pass with in-memory tickets | Yes |
| CI gates on evaluation thresholds | Evaluations are run by script, not gated in CI | **No** |

## 5. Scope
**In:** F1-F13, Jira Cloud integration (REST and the hosted Atlassian MCP server), web UI (Chainlit), evaluation scripts, README, architecture diagram, demo.
**Out:** SSO/login (brief FAQ: not required), voice, multilingual, multi-tenant support, a separate API server, IT and HR sub-agents, a semantic (similarity-matching) cache.
**Bonus delivered:** hybrid search with a reranker, evaluation pipeline (custom scripts and LangSmith), user-facing UI, Redis caching (exact-question answer cache and routing cache), conversation persistence in Postgres.

## 6. Key Decisions
Python 3.11+, LangGraph (state machine with `interrupt()` for confirmations), Chainlit web UI, OpenAI `gpt-4.1-mini` with a fallback model and `text-embedding-3-small` embeddings, BM25 + reciprocal rank fusion + cross-encoder rerank, Jira Cloud via REST or the hosted Atlassian MCP server. Storage is optional and shared: Postgres with pgvector (vector index, embedding cache, conversations, ticket records, token log) and Redis (caches, rate limits, daily token count), each falling back to local files (ChromaDB, SQLite) or memory. Tracing and evaluation use LangSmith and custom scripts; FastAPI, Langfuse and Ragas from the first plan were not used. LLM, retriever and ticketing sit behind interfaces so providers can be swapped.

## 7. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Jira free tier cannot filter by reporter email | Sanitised email label + JQL, plus an email-to-ticket record (Postgres or SQLite) |
| Threshold drift as KB changes | Calibrate on golden set; re-run eval in CI |
| Unauthenticated email lets anyone view another's tickets | Matches the brief. For any shared deployment add sign-in or restrict access by network; email verification is listed as future work |
| Employee data sent to external LLM | Confirm firm policy; provider is configurable (incl. local Ollama) |
| LLM or Jira outage | Retries, fallback model, graceful degradation, failure-injection tests |
