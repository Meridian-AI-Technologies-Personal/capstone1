"""Tests never use your shared services.

DATABASE_URL and REDIS_URL are blanked before any settings are read, so a developer's .env with real
Azure addresses cannot make a test connect to them. Tests that need a real Postgres opt in with
TEST_DATABASE_URL, which is separate.
"""

import os

os.environ["DATABASE_URL"] = ""
os.environ["REDIS_URL"] = ""


def _real_service_secrets_from_key_vault():
    """With KEY_VAULT_URL set, the tests that need real services read them from the vault, not .env.

    OPENAI_API_KEY enables the live retrieval tests and TEST_DATABASE_URL enables the Postgres tests
    (which work in a temporary database of their own). If the vault cannot be reached those tests
    simply skip.
    """
    try:
        from app.core.config import Settings
        from app.core.keyvault import load_secrets, open_secret_client

        settings = Settings()
        if not settings.key_vault_url:
            return
        client = open_secret_client(
            settings.key_vault_url, settings.key_vault_interactive, settings.azure_tenant_id
        )
        secrets = load_secrets(client, ["openai_api_key", "database_url"])
    except Exception:
        return
    if secrets.get("openai_api_key"):
        os.environ.setdefault("OPENAI_API_KEY", secrets["openai_api_key"])
    if secrets.get("database_url"):
        os.environ.setdefault("TEST_DATABASE_URL", secrets["database_url"])


_real_service_secrets_from_key_vault()

# From here on the tests must never reach the vault: the ones that check defaults and isolation build
# their own settings, and a vault would add values (a key, tracing on) they do not expect.
os.environ["KEY_VAULT_URL"] = ""
