"""Assemble a real agent from the settings."""

from __future__ import annotations

from app.agent.graph import Agent
from app.agent.memory import open_checkpointer
from app.agent.state import Deps
from app.core.config import Settings, get_settings
from app.core.kv import open_kv
from app.core.logging import install_log_masking
from app.core.safety import RateLimiter, SharedRateLimiter
from app.core.sql import shared_sql
from app.core.tracing import open_tracer
from app.core.usage import TokenMeter, UsageLog
from app.llm.client import FallbackLLMClient, OpenAIChatClient
from app.llm.port import LLMClient
from app.rag.cache import CachedAnswers
from app.rag.service import open_answer_service
from app.tickets.jira import JiraTickets
from app.tickets.jira_mcp import McpJiraTickets, McpTransport
from app.tickets.memory import InMemoryTickets
from app.tickets.port import TicketPort
from app.tickets.store import TicketStore


def open_llm(settings: Settings, meter: TokenMeter | None = None) -> LLMClient:
    key = settings.openai_api_key.get_secret_value()
    names = dict.fromkeys(n for n in (settings.llm_model, settings.llm_fallback_model) if n)
    return FallbackLLMClient(
        *[
            OpenAIChatClient(key, name, timeout=settings.llm_timeout_seconds, meter=meter)
            for name in names
        ]
    )


def open_jira(settings: Settings, sql=None) -> JiraTickets:
    return JiraTickets(
        settings.jira_base_url,
        settings.jira_user_email,
        settings.jira_api_token.get_secret_value(),
        settings.jira_project_key,
        issue_type=settings.jira_issue_type,
        store=TicketStore(sql or settings.sqlite_path),
    )


def open_jira_mcp(settings: Settings, sql=None) -> McpJiraTickets:
    return McpJiraTickets(
        settings.jira_base_url,
        settings.jira_project_key,
        McpTransport(settings.mcp_token_path),
        issue_type=settings.jira_issue_type,
        store=TicketStore(sql or settings.sqlite_path),
    )


def open_tickets(settings: Settings, sql=None) -> TicketPort:
    if settings.jira_backend == "mcp":
        return open_jira_mcp(settings, sql)
    return open_jira(settings, sql)


def open_agent(settings: Settings | None = None, *, practice: bool = False) -> Agent:
    """`practice=True` keeps tickets in memory, so nothing is created in Jira."""
    settings = settings or get_settings()
    install_log_masking()
    database_url = settings.database_url.get_secret_value()
    redis_url = settings.redis_url.get_secret_value()
    kv = open_kv(redis_url)
    sql = shared_sql(database_url, settings.sqlite_path)
    meter = TokenMeter(kv, settings.daily_token_limit, UsageLog(sql))
    tickets: TicketPort = InMemoryTickets() if practice else open_tickets(settings, sql)
    answers = CachedAnswers(
        open_answer_service(settings, meter),
        size=settings.answer_cache_size,
        ttl=settings.answer_cache_ttl_seconds,
        kv=kv if redis_url else None,
        namespace=f"{settings.llm_model}:{settings.embedding_model}",
    )
    # Practice tickets vanish on exit, so practice conversations are not kept either.
    keep = settings.persist_conversations and not practice
    return Agent(
        Deps(
            answers=answers,
            llm=open_llm(settings, meter),
            tickets=tickets,
            cache=kv,
            cache_ttl=settings.answer_cache_ttl_seconds,
        ),
        checkpointer=open_checkpointer(settings.checkpoint_path, database_url) if keep else None,
        limiter=(
            SharedRateLimiter(kv, settings.rate_limit_per_minute)
            if redis_url
            else RateLimiter(settings.rate_limit_per_minute)
        ),
        tracer=open_tracer(settings),
    )
