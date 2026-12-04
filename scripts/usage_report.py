"""Show model token use and cost by day and step, from the usage log.

Usage:  python scripts/usage_report.py
Reads the same database the app writes to: Postgres if DATABASE_URL is set, else the SQLite file.
Costs use the list prices in app/core/usage.py; a model without a listed price shows no cost.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.kv import open_kv  # noqa: E402
from app.core.sql import open_sql  # noqa: E402
from app.core.usage import TokenMeter, UsageLog  # noqa: E402


def main() -> int:
    settings = get_settings()
    sql = open_sql(settings.database_url.get_secret_value(), settings.sqlite_path)
    rows = UsageLog(sql).by_day_and_step()
    print(f"Usage log on {sql.kind}.")
    if not rows:
        print("No model calls recorded yet.")
    else:
        print(
            f"{'day':<11}{'step':<18}{'calls':>6}{'input':>10}{'cached':>9}{'output':>9}{'cost $':>10}"
        )
        for day, step, calls, tokens_in, cached, tokens_out, cost in rows:
            cost_text = f"{cost:.4f}" if cost is not None else "-"
            print(
                f"{day:<11}{step or '-':<18}{calls:>6}{tokens_in or 0:>10}{cached or 0:>9}{tokens_out or 0:>9}{cost_text:>10}"
            )
    meter = TokenMeter(open_kv(settings.redis_url.get_secret_value()), settings.daily_token_limit)
    limit = f"of {settings.daily_token_limit:,}" if settings.daily_token_limit else "(no limit)"
    print(f"Counted today: {meter.used_today():,} tokens {limit}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
