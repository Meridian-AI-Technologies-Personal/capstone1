"""Copy your .env settings into an Azure Key Vault, one secret per setting. Run it yourself.

Usage:  python scripts/import_env_to_keyvault.py            dry run: lists the secret names, writes nothing
        python scripts/import_env_to_keyvault.py --apply    writes them to the vault in KEY_VAULT_URL

Only settings the app knows are copied (the name becomes e.g. OPENAI-API-KEY). Blank values, the Key
Vault settings themselves and settings ending in _PATH (they describe one machine, and everything in
the vault applies everywhere it is used) are skipped; add --skip NAME to leave others out, such as
JIRA_BACKEND if your .env says mcp but the hosted app should use rest. Values are never printed. Writing needs the "Key Vault
Secrets Officer" role on the vault. Once the vault has everything, you can delete .env and keep only
KEY_VAULT_URL in the environment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.core.keyvault import NOT_FROM_VAULT, open_secret_client, to_secret_name  # noqa: E402


def secrets_from_env_file(
    path: Path, known: list[str], skip: tuple[str, ...] = ()
) -> dict[str, str]:
    """Secret name to value, for every non-blank setting in the file that the app knows."""
    skipped = {s.upper().replace("-", "_") for s in skip}
    wanted = {
        n.upper(): n
        for n in known
        if n not in NOT_FROM_VAULT and not n.endswith("_path") and n.upper() not in skipped
    }
    values = dotenv_values(path)
    return {
        to_secret_name(wanted[key.upper()]): value
        for key, value in values.items()
        if key.upper() in wanted and value not in (None, "")
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply", action="store_true", help="write to the vault (default: dry run)"
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument(
        "--skip", nargs="*", default=[], metavar="NAME", help="settings to leave out"
    )
    args = parser.parse_args()

    settings = Settings()
    if not args.env_file.exists():
        print(f"{args.env_file} not found.")
        return 1
    secrets = secrets_from_env_file(args.env_file, list(Settings.model_fields), tuple(args.skip))
    print(f"{len(secrets)} settings in {args.env_file.name} would become secrets:")
    for name in sorted(secrets):
        print(f"  {name}")
    if not args.apply:
        print("\nDry run: nothing was written. Add --apply to write them.")
        return 0
    if not settings.key_vault_url:
        print("\nSet KEY_VAULT_URL (an environment variable or in .env) before using --apply.")
        return 1
    try:
        client = open_secret_client(
            settings.key_vault_url, settings.key_vault_interactive, settings.azure_tenant_id
        )
        for name, value in sorted(secrets.items()):
            client.set_secret(name, value)
    except Exception as error:
        print(f"\nFAILED after sign-in or writing: {type(error).__name__}")
        print("Check you are signed in to Azure and have the 'Key Vault Secrets Officer' role.")
        return 1
    print(f"\nWrote {len(secrets)} secrets. Verify with: python scripts/check_keyvault.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
