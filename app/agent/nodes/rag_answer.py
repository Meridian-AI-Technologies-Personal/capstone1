"""Route a message, then retrieve, gate and generate a grounded answer with its sources."""

from __future__ import annotations

from langgraph.types import Command

from app.agent.nodes.classify import classify
from app.agent.sensitive import reply_for
from app.agent.parsing import TICKET_KEY, asks_for_more, find_email
from app.agent.state import AgentState, Deps, say
from app.rag.confidence import Resolution


def route(state: AgentState, deps: Deps) -> Command:
    text = state["text"]
    result = classify(deps.llm, text, state.get("history", []), deps.cache, deps.cache_ttl)
    update: dict = {"route": result.intent, "create_failed": False, "email_attempts": 0}
    if email := find_email(text):
        update["email"] = email

    if result.sensitive:  # worded in a way the patterns did not catch
        update.update(route="sensitive", issue="", sensitive_kind=result.sensitive)
        return Command(update=update, goto="sensitive")
    follow_up = result.intent in ("kb_question", "ambiguous", "smalltalk") and (
        asks_for_more(text) or result.wants_more
    )
    if follow_up and state.get("last_answer"):
        return Command(update={**update, "route": "more_info"}, goto="more_info")
    if result.intent == "create_ticket":
        return Command(
            update={**update, "route": "ticket_create", "issue": result.issue}, goto="ask_issue"
        )
    if result.intent == "ticket_status":
        key = TICKET_KEY.search(text)
        update.update(after_email="status", wanted_key=key.group(0).upper() if key else "")
        return Command(update=update, goto="collect_email")
    if result.intent == "update_ticket":
        key = TICKET_KEY.search(text)
        update.update(after_email="update", wanted_key=key.group(0).upper() if key else "")
        return Command(update={**update, "route": "ticket_update"}, goto="collect_email")
    if result.intent == "kb_question":
        return Command(update={**update, "issue": result.question}, goto="answer")
    return Command(update=update, goto="smalltalk")


def sensitive(state: AgentState) -> dict:
    """The right contact for a personal matter the classifier recognised."""
    return say(reply_for(state.get("sensitive_kind", "harassment")))


def _with_sources(reply) -> str:
    seen = dict.fromkeys(f"{s.doc_id} {s.title}" for s in reply.sources)
    return f"{reply.text}\n\nSources:" + "".join(f"\n  - {name}" for name in seen)


def _remember(question: str, reply, previous: dict) -> dict:
    """Everything told so far on this subject, and the sections it came from."""
    return {
        "question": question,
        "told": f"{previous.get('told', '')}\n{reply.text}".strip()[-4000:],
        "chunks": [*previous.get("chunks", []), *(s.chunk_id for s in reply.sources)],
        "documents": sorted({*previous.get("documents", []), *(s.doc_id for s in reply.sources)}),
    }


def answer(state: AgentState, deps: Deps) -> Command:
    question = state["issue"][:2000]
    reply = deps.answers.ask(question)
    if reply.resolution is Resolution.ANSWER:
        update = say(
            _with_sources(reply), route="rag_answer", last_answer=_remember(question, reply, {})
        )
        return Command(update=update, goto="__end__")
    return Command(update=say(reply.text, route="escalate", last_answer={}), goto="offer")


def more_info(state: AgentState, deps: Deps) -> Command:
    """Add to the previous answer, or say there is nothing more and offer a ticket."""
    last = state["last_answer"]
    question = last["question"]
    reply = deps.answers.ask_more(question, last["told"], last["chunks"], last["documents"])
    if reply.resolution is Resolution.ANSWER:
        update = say(_with_sources(reply), last_answer=_remember(question, reply, last))
        return Command(update=update, goto="__end__")
    update = say(reply.text, route="escalate", issue=question, last_answer={})
    return Command(update=update, goto="offer")
