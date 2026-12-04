# Architecture

SmartDesk AI is a single-agent state machine, built as a modular monolith. The agent depends on small interfaces (language model, answer service, ticket interface), so providers can be swapped without touching the conversation logic.

## Components and data flow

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

Reading the diagram:

- **Guardrails** run in code before anything reaches a model or a ticket: sensitive matters first, then the rate limit, secret removal, rule-change blocking and input limits.
- **The agent** is a LangGraph state machine. It pauses (`interrupt`) at every question that needs the employee's answer, and the conversation is saved at each pause.
- **The answer service** retrieves with dense and keyword search, fuses and reranks the results, applies the confidence gate, asks the model for a grounded answer, and then verifies the answer against the cited text in code.
- **The ticket interface** hides Jira behind one set of operations (create, read, comment, set priority). It has a REST adapter, an MCP adapter and an in-memory practice adapter.
- **Postgres and Redis** are optional. Without them the app uses SQLite files, local ChromaDB and memory, and it falls back the same way if a configured service is unreachable.

## Conversation flow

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

The hexagon-shaped nodes (`offer, `confirm`, `select`, `anything_else`, `ask_change`, `confirm_update`, `duplicate`) are the pause points, where the graph waits for the employee. A ticket can only be created or changed after the employee confirms, and this is enforced by the graph, not by the language model. A reply that starts a new topic while the agent is waiting is routed as a fresh message.

## Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Orchestration | LangGraph state machine with `interrupt()` | Explicit states, pauses for confirmation, and saved conversations |
| Confirmation | Enforced in graph code | A prompt cannot be talked out of it |
| Retrieval | Dense + BM25, fused with reciprocal rank fusion, reranked by a cross-encoder | Exact terms and meaning both count; scores feed the escalation gate |
| Grounding | The model must quote its sources; code checks the quotes, numbers and links | A model saying "supported" is a claim, not proof |
| Escalation | Weak retrieval, an unconfirmed answer or a model failure leads to a ticket offer | Never guess |
| Storage | Optional Postgres (pgvector) and Redis with local fallbacks | Runs anywhere, scales when needed |
| Jira | Port with REST and MCP adapters, plus an email-to-ticket record | Employees are not Jira users; works on the free tier |

See [operations.md](operations.md) for safeguards and cost control, and [../README.md](../README.md) for setup.
