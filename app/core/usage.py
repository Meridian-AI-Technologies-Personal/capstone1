"""Count model tokens: a log of every call, and a daily limit that stops paid calls when reached.

The daily total lives in the shared key-value store (Redis if configured), so every copy of the app
counts together. When the limit is reached, model calls are refused; the assistant then behaves as
it does when the model is down: it offers a ticket instead of answering. 0 turns the limit off.
Embedding calls for search are not counted: they cost a tiny fraction of chat calls.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.core.kv import KV
from app.core.sql import Sql

log = logging.getLogger(__name__)

# US dollars per million tokens: (input, cached input, output). List prices at the time of writing;
# edit if they change. A model not listed is logged without a cost.
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
}


def cost_usd(model: str, prompt: int, cached: int, completion: int) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    fresh_in, cached_in, out = price
    return ((prompt - cached) * fresh_in + cached * cached_in + completion * out) / 1_000_000


class UsageLog:
    def __init__(self, sql: Sql) -> None:
        self._sql = sql
        sql.execute(
            "CREATE TABLE IF NOT EXISTS llm_usage (at TEXT NOT NULL, day TEXT NOT NULL, model TEXT, "
            "step TEXT, prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER, "
            "cost_usd DOUBLE PRECISION)"
        )

    def add(
        self, when: datetime, model: str, step: str, prompt: int, cached: int, completion: int
    ) -> None:
        self._sql.execute(
            "INSERT INTO llm_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                when.isoformat(),
                when.date().isoformat(),
                model,
                step,
                prompt,
                cached,
                completion,
                cost_usd(model, prompt, cached, completion),
            ),
        )

    def by_day_and_step(self) -> list[tuple]:
        return self._sql.all(
            "SELECT day, step, COUNT(*), SUM(prompt_tokens), SUM(cached_tokens), "
            "SUM(completion_tokens), SUM(cost_usd) FROM llm_usage GROUP BY day, step "
            "ORDER BY day DESC, step"
        )


class TokenMeter:
    DAY = 2 * 24 * 3600  # the counter for a day is kept a little longer than the day

    def __init__(self, kv: KV, daily_limit: int = 0, log_to: UsageLog | None = None) -> None:
        self._kv, self.daily_limit, self._log = kv, daily_limit, log_to

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def used_today(self) -> int:
        return int(self._kv.get(f"tokens:{self._today()}") or 0)

    def exhausted(self) -> bool:
        return self.daily_limit > 0 and self.used_today() >= self.daily_limit

    def record(self, model: str, step: str, prompt: int, cached: int, completion: int) -> None:
        try:
            total = self._kv.incr(f"tokens:{self._today()}", self.DAY, prompt + completion)
            if (
                self.daily_limit
                and total >= self.daily_limit
                and total - prompt - completion < self.daily_limit
            ):
                log.warning("the daily token limit of %s has been reached", self.daily_limit)
            if self._log:
                self._log.add(datetime.now(timezone.utc), model, step, prompt, cached, completion)
        except Exception as error:  # counting must never break an answer
            log.warning("could not record token usage (%s)", type(error).__name__)
