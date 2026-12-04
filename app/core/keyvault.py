"""Optional Azure Key Vault source for settings: secrets come from the vault instead of `.env`.

Set `KEY_VAULT_URL` (for example `https://my-vault.vault.azure.net/`). Any setting stored in the vault as
a secret named like the variable, with hyphens in place of underscores (`OPENAI-API-KEY` for
`OPENAI_API_KEY`), is then used. Order of precedence, highest first: real environment variables, Key
Vault, `.env`, defaults. With no `KEY_VAULT_URL` nothing here runs and nothing is imported.

Sign-in uses Azure's default credential chain: a managed or workload identity when hosted, a signed-in
Azure CLI or Visual Studio Code, or service principal variables. For a first local run on a machine with
none of those, set `KEY_VAULT_INTERACTIVE=true` to sign in through a browser. If the vault cannot be
reached, the app logs a warning and carries on with the environment and `.env`. Secret values are never
logged.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

log = logging.getLogger(__name__)

# Settings about the vault itself are never read from it.
NOT_FROM_VAULT = {"key_vault_url", "key_vault_interactive", "azure_tenant_id"}
# If the vault will not list its secrets, these are fetched by name (the ones that must not sit in .env).
KNOWN_SECRETS = (
    "openai_api_key",
    "jira_api_token",
    "database_url",
    "redis_url",
    "langsmith_api_key",
)


# Azure's names for "no usable sign-in". When the first call fails like this, every later call would too,
# so the whole load stops at once instead of trying each secret.
AUTH_FAILURES = ("ClientAuthenticationError", "CredentialUnavailableError")


def _is_auth_failure(error: Exception) -> bool:
    return type(error).__name__ in AUTH_FAILURES


def to_secret_name(field_name: str) -> str:
    """OPENAI_API_KEY becomes OPENAI-API-KEY: Key Vault names allow letters, digits and hyphens."""
    return field_name.upper().replace("_", "-")


# Who signed in through the browser (no secret in it). The sign-in itself is kept by the operating
# system's protected store, so the browser opens once, not on every run.
BROWSER_LOGIN_RECORD = Path(__file__).resolve().parents[2] / "data" / "azure_auth_record.json"


def _remembered_browser_login(scopes, tenant_id: str = ""):
    """A browser credential that signs in once and is then reused silently.

    Personal Microsoft accounts and guest users must sign in to the directory that owns the vault, so
    pass its tenant (a name like contoso.onmicrosoft.com or an ID). Left blank, Azure picks a default
    directory, which fails for those accounts.
    """
    from azure.identity import (
        AuthenticationRecord,
        InteractiveBrowserCredential,
        TokenCachePersistenceOptions,
    )

    cache = TokenCachePersistenceOptions(name="smartdesk-ai")
    record = None
    if BROWSER_LOGIN_RECORD.exists():
        record = AuthenticationRecord.deserialize(BROWSER_LOGIN_RECORD.read_text(encoding="utf-8"))
    credential = InteractiveBrowserCredential(
        tenant_id=tenant_id or None,
        # The vault names its directory by ID; allow that even if a directory name was configured.
        additionally_allowed_tenants=["*"],
        cache_persistence_options=cache,
        authentication_record=record,
    )
    if record is None:  # first time: open the browser, then remember who signed in
        record = credential.authenticate(scopes=list(scopes))
        BROWSER_LOGIN_RECORD.parent.mkdir(parents=True, exist_ok=True)
        BROWSER_LOGIN_RECORD.write_text(record.serialize(), encoding="utf-8")
    return credential


class DefaultThenBrowser:
    """Azure's default credentials first; only if none works, a remembered browser sign-in.

    Hosted, a managed or workload identity answers first and no browser is ever involved.
    """

    def __init__(self, default, make_browser=_remembered_browser_login, tenant_id: str = ""):
        self._default, self._make_browser, self._browser = default, make_browser, None
        self._tenant_id = tenant_id

    def get_token(self, *scopes, **kwargs):
        try:
            return self._default.get_token(*scopes, **kwargs)
        except Exception as error:
            if not _is_auth_failure(error):
                raise
        if self._browser is None:
            self._browser = self._make_browser(scopes, self._tenant_id)
        return self._browser.get_token(*scopes, **kwargs)


def open_secret_client(vault_url: str, interactive: bool = False, tenant_id: str = ""):
    """A Key Vault client. With `interactive`, falls back to a remembered browser sign-in."""
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    # Azure's library logs a long diagnostic for every failed credential; the app reports one line.
    logging.getLogger("azure.identity").setLevel(logging.ERROR)
    credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    if interactive:
        credential = DefaultThenBrowser(credential, tenant_id=tenant_id)
    return SecretClient(vault_url=vault_url, credential=credential)


def _names_in_vault(client, wanted: dict[str, str]) -> list[str]:
    """Secret names that exist in the vault and match a setting."""
    try:
        listed = {p.name for p in client.list_properties_of_secrets() if p.enabled is not False}
        return [name for name in wanted if name in listed]
    except Exception as error:  # listing needs a permission that reading one secret does not
        if _is_auth_failure(error):
            raise
        log.info(
            "could not list Key Vault secrets, trying the known ones (%s)", type(error).__name__
        )
        return [to_secret_name(f) for f in KNOWN_SECRETS if to_secret_name(f) in wanted]


def load_secrets(client, field_names: list[str]) -> dict[str, str]:
    """Setting name to value, for every setting that is stored in the vault."""
    wanted = {to_secret_name(n): n for n in field_names if n not in NOT_FROM_VAULT}
    found: dict[str, str] = {}
    for secret_name in _names_in_vault(client, wanted):
        try:
            value = client.get_secret(secret_name).value
        except Exception as error:  # missing, disabled or not permitted: skip it, say which kind
            if _is_auth_failure(error):
                raise
            log.info("Key Vault secret %s not used (%s)", secret_name, type(error).__name__)
            continue
        if value:
            found[wanted[secret_name]] = value
    return found


class KeyVaultSource(PydanticBaseSettingsSource):
    def __init__(
        self,
        settings_cls: type[BaseSettings],
        vault_url: str,
        interactive: bool = False,
        tenant_id: str = "",
    ):
        super().__init__(settings_cls)
        self._url, self._interactive, self._tenant = vault_url, interactive, tenant_id

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False  # everything is loaded in one pass, in __call__

    def __call__(self) -> dict[str, Any]:
        if not self._url:
            return {}
        try:
            client = open_secret_client(self._url, self._interactive, self._tenant)
            found = load_secrets(client, list(self.settings_cls.model_fields))
        except Exception as error:
            # Only the type of the error: its text can contain the vault address or account details.
            log.warning(
                "Key Vault unavailable, using environment and .env (%s)", type(error).__name__
            )
            return {}
        log.info("loaded %d settings from Key Vault", len(found))
        return found
