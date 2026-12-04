"""Redis and Postgres support, tested without either: fakes for Redis, SQLite for the database.

A real Postgres check runs only when TEST_DATABASE_URL is set (it uses a scratch schema).
"""

import json
import os
import sqlite3
import uuid
from types import SimpleNamespace

import fakeredis
import pytest

from app.agent.memory import open_checkpointer
from app.agent.nodes.classify import classify
from app.core import sql as sql_module
from app.core.kv import MemoryKV, RedisKV, ResilientKV, open_kv
from app.core.safety import SharedRateLimiter
from app.core.sql import Sql, open_sql
from app.core.usage import TokenMeter, UsageLog, cost_usd
from app.llm.client import OpenAIChatClient
from app.llm.port import LLMError, LLMReply
from app.rag.cache import CachedAnswers
from app.tickets.store import TicketStore
from test_agent import FakeAnswers
from test_answerer import FakeSDK


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def redis_kv():
    return RedisKV("redis://unused", client=fakeredis.FakeRedis(decode_responses=True))


# ------------------------------------------------------------------------------------ key-value


@pytest.mark.parametrize("make", [lambda: MemoryKV(), redis_kv])
def test_values_are_stored_and_counters_add_up(make):
    kv = make()
    assert kv.get("a") is None
    kv.set("a", "1", 60)
    assert kv.get("a") == "1"
    assert [kv.incr("n", 60, 5), kv.incr("n", 60, 7)] == [5, 12]


def test_memory_entries_expire_and_counters_keep_their_first_expiry():
    clock = Clock()
    kv = MemoryKV(clock)
    kv.set("a", "1", 10)
    kv.incr("n", 10)
    clock.now = 6
    kv.incr("n", 10)  # does not extend the life of the counter
    clock.now = 11
    assert kv.get("a") is None and kv.get("n") is None


def test_redis_keys_are_prefixed_and_expire():
    client = fakeredis.FakeRedis(decode_responses=True)
    kv = RedisKV("redis://unused", client=client)
    kv.set("a", "1", 60)
    assert client.get("smartdesk:a") == "1" and 0 < client.ttl("smartdesk:a") <= 60


class BrokenKV:
    calls = 0

    def _fail(self, *args, **kwargs):
        self.calls += 1
        raise ConnectionError("down")

    get = set = incr = _fail


def test_a_redis_outage_falls_back_to_memory_and_recovers():
    clock, broken = Clock(), BrokenKV()
    kv = ResilientKV(broken, MemoryKV(clock), clock, retry_after=30)
    kv.set("a", "1", 100)
    assert kv.get("a") == "1" and kv.incr("n", 100) == 1
    assert broken.calls == 1  # not retried on every call
    clock.now = 31
    kv.get("a")
    assert broken.calls == 2


def test_no_redis_url_means_memory():
    assert isinstance(open_kv(""), MemoryKV)


# ------------------------------------------------------------------------------ shared answers


def test_cached_answers_are_shared_between_app_copies_and_namespaces():
    kv = redis_kv()
    service = FakeAnswers()
    first = CachedAnswers(service, kv=kv, namespace="m1").ask("How do I reset my password?")
    second_copy = CachedAnswers(FailingAnswers(), kv=kv, namespace="m1")
    again = second_copy.ask("please how do i reset my password")
    assert again.text == first.text and again.sources == first.sources
    assert again.resolution is first.resolution and again.verdict is first.verdict
    with pytest.raises(AssertionError):  # another namespace (other models) does not share it
        CachedAnswers(FailingAnswers(), kv=kv, namespace="m2").ask("How do I reset my password?")


class FailingAnswers:
    def ask(self, question):
        raise AssertionError("should have come from the cache")


def test_shared_cache_stores_no_question_text_and_ignores_damaged_entries():
    client = fakeredis.FakeRedis(decode_responses=True)
    kv = RedisKV("x", client=client)
    cached = CachedAnswers(FakeAnswers(), kv=kv, namespace="m")
    cached.ask("How do I reset my password?")
    keys = [k.decode() if isinstance(k, bytes) else k for k in client.keys("*")]
    assert keys and not any("password" in k for k in keys)
    client.set(keys[0], "not json")
    assert cached.ask("How do I reset my password?").text  # damaged entry: answered again


def test_ticket_offers_are_not_shared():
    client = fakeredis.FakeRedis(decode_responses=True)
    CachedAnswers(FakeAnswers(), kv=RedisKV("x", client=client)).ask("monitor flickering")
    assert client.keys("*") == []


# ----------------------------------------------------------------------------------- route cache


class CountingLLM:
    calls = 0

    def complete_json(self, system, user, schema_name, schema):
        self.calls += 1
        return LLMReply(
            {"intent": "kb_question", "question": "How do I reset my password?"}, "fake"
        )


def test_an_opening_message_is_routed_once():
    kv, llm = MemoryKV(), CountingLLM()
    history = [("user", "reset password help")]
    first = classify(llm, "reset password help", history, kv)
    second = classify(llm, "Reset  password, HELP!", history, kv)
    assert llm.calls == 1 and first == second and first.intent == "kb_question"


def test_follow_ups_messages_with_addresses_and_fallbacks_are_not_cached():
    kv, llm = MemoryKV(), CountingLLM()
    later = [("user", "a"), ("assistant", "b"), ("user", "why")]
    classify(llm, "why", later, kv)
    classify(llm, "why", later, kv)
    assert llm.calls == 2  # depends on history
    classify(llm, "my mail is jane.doe@meridian.example.com", [("user", "x")], kv)
    classify(llm, "my mail is jane.doe@meridian.example.com", [("user", "x")], kv)
    assert llm.calls == 4

    class Down:
        calls = 0

        def complete_json(self, *args):
            self.calls += 1
            raise LLMError("down")

    down = Down()
    classify(down, "vpn help", [("user", "vpn help")], kv)
    classify(down, "vpn help", [("user", "vpn help")], kv)
    assert down.calls == 2  # a keyword guess made while the model was down is not remembered


# ---------------------------------------------------------------------------------- rate limiter


def test_shared_rate_limit_counts_per_conversation_and_window():
    clock = Clock()
    limiter = SharedRateLimiter(MemoryKV(), 2, 60, clock=clock)
    assert [limiter.allow("a") for _ in range(3)] == [True, True, False]
    assert limiter.allow("b")
    clock.now = 61
    assert limiter.allow("a")
    assert SharedRateLimiter(MemoryKV(), 0).allow("x")
    assert SharedRateLimiter(BrokenKV(), 1).allow("x")  # an unreachable counter never blocks people


# --------------------------------------------------------------------------------- token meter


def usage_response(prompt=100, completion=20, cached=40):
    message = SimpleNamespace(content=json.dumps({"ok": 1}), refusal=None)
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=message)], usage=usage
    )


def test_tokens_are_counted_logged_and_the_daily_limit_stops_calls(tmp_path):
    usage_log = UsageLog(Sql(path=tmp_path / "u.db"))
    meter = TokenMeter(MemoryKV(), daily_limit=250, log_to=usage_log)
    sdk = FakeSDK(usage_response(), usage_response(), usage_response())
    client = OpenAIChatClient(model="gpt-4.1-mini", client=sdk, wait=lambda *_: 0, meter=meter)

    client.complete_json("s", "u", "route", {})
    assert meter.used_today() == 120 and not meter.exhausted()
    client.complete_json("s", "u", "grounded_answer", {})
    assert meter.used_today() == 240
    client.complete_json("s", "u", "route", {})  # crosses the limit; this call was still allowed
    assert meter.exhausted()
    with pytest.raises(LLMError, match="daily token limit"):
        client.complete_json("s", "u", "route", {})
    assert len(sdk.requests) == 3  # nothing was sent once the limit was reached

    rows = {row[1]: row for row in usage_log.by_day_and_step()}
    assert rows["route"][2] == 2 and rows["route"][3] == 200 and rows["route"][5] == 40
    assert rows["route"][6] == pytest.approx(cost_usd("gpt-4.1-mini", 100, 40, 20) * 2)


def test_limit_zero_means_no_limit_and_unknown_models_have_no_cost():
    meter = TokenMeter(MemoryKV(), daily_limit=0)
    meter.record("gpt-4.1-mini", "route", 10**9, 0, 0)
    assert not meter.exhausted() and cost_usd("some-new-model", 1, 0, 1) is None


def test_a_logging_failure_never_breaks_a_call():
    class BadLog:
        def add(self, *args):
            raise RuntimeError("database down")

    meter = TokenMeter(MemoryKV(), 100, BadLog())
    meter.record("gpt-4.1-mini", "route", 10, 0, 5)
    assert meter.used_today() == 15


# ----------------------------------------------------------------------------------- ticket store


def test_ticket_store_orders_newest_first_and_never_duplicates_a_draft(tmp_path):
    store = TicketStore(tmp_path / "t.db")
    store.record("SD-1", "Jane@Meridian.example.com", "r1")
    store.record("SD-2", "jane@meridian.example.com", "r2")
    store.record("SD-1", "jane@meridian.example.com", "r1")  # recorded again: moves to the front
    assert store.keys_for("JANE@meridian.example.com") == ["SD-1", "SD-2"]
    assert store.key_for_request("r2") == "SD-2" and store.key_for_request("zzz") is None
    store.record("SD-3", "jane@meridian.example.com", "r2")  # same draft, new key: the latest wins
    assert store.key_for_request("r2") == "SD-3"


def test_a_ticket_file_from_an_earlier_version_still_works(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE tickets (ticket_key TEXT PRIMARY KEY, email TEXT NOT NULL, request_id TEXT UNIQUE)"
        )
        db.execute("INSERT INTO tickets VALUES ('SD-1', 'a@b.example.com', 'r1')")
    store = TicketStore(path)
    store.record("SD-2", "a@b.example.com", "r2")
    assert store.keys_for("a@b.example.com") == ["SD-2", "SD-1"]


# ------------------------------------------------------------------------ Postgres, unreachable


def test_unreachable_postgres_falls_back_to_sqlite(tmp_path, monkeypatch):
    def refuse(url, **kwargs):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(sql_module, "postgres_pool", refuse)
    assert open_sql("postgresql://u:p@nowhere/db", tmp_path / "s.db").kind == "sqlite"
    assert open_sql("", tmp_path / "s.db").kind == "sqlite"
    saver = open_checkpointer(tmp_path / "c.db", "postgresql://u:p@nowhere/db")
    assert type(saver).__name__ == "SqliteSaver"


def test_the_database_url_is_never_logged(tmp_path, monkeypatch, caplog):
    def refuse(url, **kwargs):
        raise ConnectionError(f"could not connect to {url}")

    monkeypatch.setattr(sql_module, "postgres_pool", refuse)
    open_sql("postgresql://admin:Sup3rSecret@host/db", tmp_path / "s.db")
    assert "Sup3rSecret" not in caplog.text


# ------------------------------------------------------------------------- real Postgres (opt-in)


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to run")
def test_postgres_store_log_and_checkpointer_in_a_scratch_schema():
    import psycopg

    url = os.environ["TEST_DATABASE_URL"]
    schema = "test_" + uuid.uuid4().hex[:10]
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
    try:
        pool = sql_module.postgres_pool(url, options=f"-c search_path={schema}")
        db = Sql(pool=pool)
        store = TicketStore(db)
        store.record("SD-1", "a@b.example.com", "r1")
        store.record("SD-2", "a@b.example.com", "r2")
        store.record("SD-1", "a@b.example.com", "r1")
        assert store.keys_for("a@b.example.com") == ["SD-1", "SD-2"]
        usage = UsageLog(db)
        meter = TokenMeter(MemoryKV(), 0, usage)
        meter.record("gpt-4.1-mini", "route", 100, 0, 10)
        assert usage.by_day_and_step()[0][2] == 1
        pool.close()
    finally:
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")
