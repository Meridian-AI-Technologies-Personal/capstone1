"""Check the Azure Key Vault setup: which settings the vault supplies. Never prints a secret value.

Usage:  python scripts/check_keyvault.py
Needs KEY_VAULT_URL (in the environment or .env) and a sign-in Azure can find: a managed or workload
identity, a signed-in Azure CLI or Visual Studio Code, service principal variables, or
KEY_VAULT_INTERACTIVE=true for a browser sign-in.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402
from app.core.keyvault import (  # noqa: E402
    NOT_FROM_VAULT,
    open_secret_client,
    to_secret_name,
)

EXPECTED = ("openai_api_key", "jira_api_token", "database_url", "redis_url")


def main() -> int:
    settings = Settings()
    if not settings.key_vault_url:
        print("KEY_VAULT_URL is not set, so settings come from the environment and .env only.")
        print("To use a vault: KEY_VAULT_URL=https://<your-vault>.vault.azure.net/")
        return 1
    try:
        client = open_secret_client(
            settings.key_vault_url, settings.key_vault_interactive, settings.azure_tenant_id
        )
        names = sorted(
            p.name for p in client.list_properties_of_secrets() if p.enabled is not False
        )
    except ImportError:
        print('The Azure packages are not installed. Run: pip install -e ".[azure]"')
        return 1
    except Exception as error:
        print(f"Key Vault: FAILED - {type(error).__name__}")
        print(
            "  Check the address, that you are signed in to Azure, and that your identity has the"
        )
        print(
            "  'Key Vault Secrets User' role on the vault (and that the vault allows your network)."
        )
        return 1

    fields = {to_secret_name(n): n for n in Settings.model_fields if n not in NOT_FROM_VAULT}
    used = [n for n in names if n in fields]
    print(f"Key Vault: connected. {len(names)} secrets in the vault, {len(used)} match a setting.")
    for name in used:
        print(f"  used     {name}  ->  {fields[name].upper()}")
    for name in names:
        if name not in fields:
            print(f"  ignored  {name}  (no setting by that name)")
    for field in EXPECTED:
        if to_secret_name(field) not in used:
            print(
                f"  missing  {to_secret_name(field)}  (that setting falls back to the environment or .env)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
