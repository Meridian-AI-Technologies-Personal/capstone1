"""LangGraph state machine and the `Agent` wrapper the user interfaces talk to.

route -> answer -> offer -> ask_issue -> collect_email -> draft -> confirm -> create
      -> smalltalk                     collect_email -> fetch_tickets -> select
      create, fetch_tickets, select -> anything_else (yes: continue, no: end the chat)

Nodes choose the next step with `Command(goto=...)`. The graph pauses with `interrupt()` wherever
it needs the user, and the checkpointer keeps each conversation separate by `thread_id`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from app.agent.nodes import (
    escalate,
    rag_answer,
    smalltalk,
    status,
    ticket_collect,
    ticket_confirm,
    ticket_create,
    ticket_update,
    wrap_up,
)
from app.agent.nodes.guard import screen
from app.agent.sensitive import detect, reply_for
from app.agent.state import AgentState, Deps, say
from app.core.safety import (
    INJECTION_REFUSAL,
    TOO_FAST,
    RateLimiter,
    looks_like_injection,
    redact_secrets,
    secrets_notice,
    strip_hidden_characters,
)
from app.core.tracing import Tracer

log = logging.getLogger(__name__)

FAILURE = "Sorry, something went wrong on my side. Please try again in a moment."


def build_graph(deps: Deps, checkpointer=None):
    graph = StateGraph(AgentState)
    bound = lambda node: partial(node, deps=deps)  # noqa: E731
    nodes = {
        "route": (
            bound(rag_answer.route),
            ("answer", "more_info", "ask_issue", "collect_email", "smalltalk", "sensitive"),
        ),
        "more_info": (bound(rag_answer.more_info), ("offer", "__end__")),
        "answer": (bound(rag_answer.answer), ("offer", "__end__")),
        "offer": (escalate.offer, ("ask_issue", "collect_email", "route", "__end__")),
        "ask_issue": (ticket_collect.ask_issue, ("collect_email", "__end__")),
        "collect_email": (
            ticket_collect.collect_email,
            ("draft", "fetch_tickets", "find_for_update", "collect_email", "route", "__end__"),
        ),
        "draft": (bound(ticket_collect.draft), ("confirm", "duplicate")),
        "duplicate": (ticket_collect.duplicate, ("ask_change", "route", "__end__")),
        "find_for_update": (
            bound(ticket_update.find_for_update),
            ("ask_change", "select_for_update", "offer", "__end__"),
        ),
        "select_for_update": (ticket_update.select_for_update, ("ask_change", "route", "__end__")),
        "ask_change": (bound(ticket_update.ask_change), ("confirm_update", "__end__")),
        "confirm_update": (
            bound(ticket_update.confirm_update),
            ("apply_update", "confirm_update", "__end__"),
        ),
        "apply_update": (
            bound(ticket_update.apply_update),
            ("confirm_update", "anything_else"),
        ),
        "confirm": (bound(ticket_confirm.confirm), ("create", "confirm", "__end__")),
        "create": (bound(ticket_create.create), ("confirm", "duplicate", "anything_else")),
        "fetch_tickets": (
            bound(status.fetch_tickets),
            ("offer", "select", "anything_else", "__end__"),
        ),
        "select": (bound(status.select), ("route", "anything_else", "__end__")),
        "anything_else": (wrap_up.anything_else, ("route", "anything_else", "__end__")),
    }
    for name, (node, destinations) in nodes.items():
        graph.add_node(name, node, destinations=destinations)
    graph.add_node("smalltalk", smalltalk.smalltalk)
    graph.add_node("sensitive", rag_answer.sensitive)
    graph.add_edge("sensitive", "__end__")
    graph.add_edge(START, "route")
    graph.add_edge("smalltalk", "__end__")
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


@dataclass(frozen=True)
class AgentReply:
    text: str
    awaiting: str | None  # "offer", "issue", "email", "confirm", "select", "more", or None
    route: str
    ended: bool = False  # the employee has finished: close the chat


class Agent:
    def __init__(
        self,
        deps: Deps,
        checkpointer=None,
        limiter: RateLimiter | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._graph = build_graph(deps, checkpointer)
        self._limiter = limiter
        self.tracer = tracer or Tracer()

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

    def state(self, thread_id: str) -> dict:
        return self._graph.get_state(self._config(thread_id)).values

    def pending(self, thread_id: str) -> AgentReply | None:
        """The question a saved conversation is still waiting on, if any."""
        snapshot = self._graph.get_state(self._config(thread_id))
        if not snapshot.interrupts:
            return None
        return self._reply(snapshot, len(snapshot.values.get("outbox", [])))

    def _sensitive(self, config: dict, snapshot, kind: str) -> AgentReply:
        """Give the right contact and drop anything in progress. The message is not stored."""
        log.warning("a message was directed to people instead of the assistant (%s)", kind)
        text = reply_for(kind)
        if snapshot.interrupts:
            text += " I've also set aside what we were doing: nothing was created or changed."
        # Writing as a node that leads to the end clears the pending question.
        self._graph.update_state(
            config, say(text, route="sensitive", draft={}, change={}, issue=""), as_node="sensitive"
        )
        return AgentReply(text=text, awaiting=None, route="sensitive")

    def send(self, thread_id: str, text: str) -> AgentReply:
        """Handle one user message and return everything the agent says in response."""
        config = self._config(thread_id)
        snapshot = self._graph.get_state(config)
        waiting = snapshot.interrupts
        said_before = len(snapshot.values.get("outbox", []))

        # Guardrails, in code, before anything reaches a model, a ticket or the conversation.
        # Sensitive matters come first: a person in trouble is never turned away by a limit.
        if kind := detect(strip_hidden_characters(text)):
            return self._sensitive(config, snapshot, kind)
        if self._limiter and not self._limiter.allow(thread_id):
            return self._reply(snapshot, said_before, extra=TOO_FAST, blocked=True)
        text = strip_hidden_characters(text)
        if refusal := screen(text):
            return self._reply(snapshot, said_before, extra=refusal, blocked=True)
        if looks_like_injection(text):
            log.warning("blocked a message that tried to change the assistant's rules")
            return self._reply(snapshot, said_before, extra=INJECTION_REFUSAL, blocked=True)
        text, removed = redact_secrets(text.strip())
        notice = secrets_notice(removed) if removed else None
        message = Command(resume=text) if waiting else {"text": text, "history": [("user", text)]}
        try:
            with self.tracer.turn(thread_id):
                self._graph.invoke(message, config | {"run_name": "smartdesk-turn"})
        except Exception:  # last line of defence: the user never sees a stack trace
            log.exception("agent turn failed")
            return self._reply(
                self._graph.get_state(config), said_before, extra=FAILURE, blocked=True
            )
        return self._reply(self._graph.get_state(config), said_before, extra=notice)

    def _reply(
        self, snapshot, said_before: int, extra: str | None = None, blocked: bool = False
    ) -> AgentReply:
        parts = list(snapshot.values.get("outbox", []))[said_before:]
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        if pending:
            parts.append(pending["prompt"])
        if extra:
            parts.insert(0, extra)
        route = snapshot.values.get("route", "")
        return AgentReply(
            text="\n\n".join(parts),
            awaiting=pending["kind"] if pending else None,
            route=route,
            ended=route == "ended" and not blocked,
        )
