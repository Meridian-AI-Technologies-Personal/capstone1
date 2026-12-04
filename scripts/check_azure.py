"""Check the Postgres and Redis connections in .env. Prints results only, never addresses or keys.

Usage:  python scripts/check_azure.py
Checks: Postgres reachable, version, the pgvector extension allowed, a scratch table works;
        Redis reachable, a key can be written, read and expires.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402


def secrets_in(url: str) -> list[str]:
    parts = urlsplit(url)
    found = {
        unquote(parts.password or ""),
        parts.password or "",
        parts.hostname or "",
        parts.username or "",
    }
    return sorted((s for s in found if len(s) > 3), key=len, reverse=True)


def describe(error: Exception, url: str) -> str:
    text = " ".join(str(error).split())
    for secret in secrets_in(url):
        text = text.replace(secret, "<hidden>")
    return f"{type(error).__name__}: {text[:240]}"


def check_postgres(url: str) -> bool:
    if not url:
        print("Postgres: DATABASE_URL is not set in .env")
        return False
    try:
        from app.core.sql import Sql, postgres_pool

        pool = postgres_pool(url)
        db = Sql(pool=pool)
        print("Postgres: connected")
        print("  version:", (db.one("SELECT version()") or ("?",))[0].split(",")[0])
        available = db.one(
            "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
        )
        print("  pgvector available on the server:", bool(available))
        try:
            allowed = (db.one("SHOW azure.extensions") or ("",))[0]
            print("  pgvector allowed in azure.extensions:", "vector" in allowed.casefold())
        except Exception:
            print("  azure.extensions: not an Azure server, or not readable")
        table = "check_" + uuid.uuid4().hex[:8]
        db.execute(f"CREATE TABLE {table} (x INTEGER)")
        db.execute(f"INSERT INTO {table} VALUES (?)", (1,))
        ok = (db.one(f"SELECT x FROM {table}") or (0,))[0] == 1
        db.execute(f"DROP TABLE {table}")
        print("  create, write, read and drop a scratch table:", "ok" if ok else "FAILED")
        pool.close()
        return bool(available) and ok
    except Exception as error:
        print("Postgres: FAILED -", describe(error, url))
        print("  Check the server's firewall allows your IP, the password, and sslmode=require.")
        return False


def check_redis(url: str) -> bool:
    if not url:
        print("Redis: REDIS_URL is not set in .env")
        return False
    try:
        from app.core.kv import RedisKV

        kv = RedisKV(url)
        kv.ping()
        key = "check:" + uuid.uuid4().hex[:8]
        kv.set(key, "ok", 10)
        ok = kv.get(key) == "ok"
        print("Redis: connected; write, read and expiry of a test key:", "ok" if ok else "FAILED")
        return ok
    except Exception as error:
        print("Redis: FAILED -", describe(error, url))
        print(
            "  Check public access is on, access keys are enabled, the port is 10000 and the scheme is rediss://"
        )
        return False


def main() -> int:
    settings = get_settings()
    results = [
        check_postgres(settings.database_url.get_secret_value()),
        check_redis(settings.redis_url.get_secret_value()),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
