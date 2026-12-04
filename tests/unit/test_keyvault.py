"""Settings from Azure Key Vault, tested with a fake vault: no Azure account and no network needed."""

import logging
from types import SimpleNamespace

import pytest

from app.core import keyvault
from app.core.config import Settings
from app.core.keyvault import load_secrets, to_secret_name


class FakeVault:
    def __init__(self, secrets, can_list=True, disabled=()):
        self.secrets, self.can_list, self.disabled = secrets, can_list, set(disabled)
        self.fetched = []

    def list_properties_of_secrets(self):
        if not self.can_list:
            raise PermissionError("not allowed to list")
        return [SimpleNamespace(name=n, enabled=n not in self.disabled) for n in self.secrets]

    def get_secret(self, name):
        self.fetched.append(name)
        if name not in self.secrets or name in self.disabled:
            raise KeyError(name)
        return SimpleNamespace(value=self.secrets[name])


@pytest.fixture()
def vault(monkeypatch):
    """Install a fake vault and return a function that builds Settings against it."""
    state = {"calls": []}

    def install(secrets, **options):
        fake = FakeVault(secrets, **options)

        def factory(url, interactive=False, tenant_id=""):
            state["calls"].append((url, interactive))
            state["tenant"] = tenant_id
            return fake

        monkeypatch.setattr(keyvault, "open_secret_client", factory)
        return fake

    install.state = state
    return install


def settings(tmp_path, dotenv="", **env):
    path = tmp_path / ".env"
    path.write_text(dotenv, encoding="utf-8")
    return Settings(_env_file=path)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in (
        "KEY_VAULT_URL",
        "KEY_VAULT_INTERACTIVE",
        "OPENAI_API_KEY",
        "LLM_MODEL",
        "DAILY_TOKEN_LIMIT",
    ):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------------- names


def test_secret_names_use_hyphens_because_key_vault_does_not_allow_underscores():
    assert to_secret_name("openai_api_key") == "OPENAI-API-KEY"
    assert to_secret_name("database_url") == "DATABASE-URL"


# ---------------------------------------------------------------------------------- precedence


def test_vault_values_replace_env_file_values(tmp_path, monkeypatch, vault):
    vault({"OPENAI-API-KEY": "from-the-vault", "LLM-MODEL": "vault-model"})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    s = settings(tmp_path, "OPENAI_API_KEY=from-dotenv\nLLM_MODEL=dotenv-model\n")
    assert s.openai_api_key.get_secret_value() == "from-the-vault"
    assert s.llm_model == "vault-model"


def test_real_environment_variables_still_win_over_the_vault(tmp_path, monkeypatch, vault):
    vault({"LLM-MODEL": "vault-model"})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    monkeypatch.setenv("LLM_MODEL", "from-the-environment")
    assert settings(tmp_path).llm_model == "from-the-environment"


def test_the_vault_address_can_come_from_the_env_file(tmp_path, vault):
    vault({"LLM-MODEL": "vault-model"})
    s = settings(tmp_path, "KEY_VAULT_URL=https://from-dotenv.vault.azure.net/\n")
    assert s.llm_model == "vault-model"
    assert vault.state["calls"] == [("https://from-dotenv.vault.azure.net/", False)]


def test_settings_that_are_not_secret_strings_are_converted(tmp_path, monkeypatch, vault):
    vault({"DAILY-TOKEN-LIMIT": "1234"})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    assert settings(tmp_path).daily_token_limit == 1234


# ------------------------------------------------------------------------------ not configured


def test_without_a_vault_address_nothing_is_contacted(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the vault must not be contacted when it is not configured")

    monkeypatch.setattr(keyvault, "open_secret_client", forbidden)
    assert settings(tmp_path, "LLM_MODEL=dotenv-model\n").llm_model == "dotenv-model"


# ---------------------------------------------------------------------------------- what is read


def test_unknown_disabled_and_empty_secrets_are_ignored(tmp_path, monkeypatch, vault):
    vault(
        {
            "SOMETHING-ELSE": "x",
            "LLM-MODEL": "vault-model",
            "RERANKER-MODEL": "m",
            "OPENAI-API-KEY": "",
        },
        disabled={"RERANKER-MODEL"},
    )
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    s = settings(tmp_path, "OPENAI_API_KEY=from-dotenv\n")
    assert s.llm_model == "vault-model"
    assert s.reranker_model != "m"
    assert s.openai_api_key.get_secret_value() == "from-dotenv"  # an empty secret does not blank it


def test_the_vault_cannot_change_which_vault_is_used(tmp_path, monkeypatch, vault):
    vault({"KEY-VAULT-URL": "https://evil.example/", "KEY-VAULT-INTERACTIVE": "true"})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    s = settings(tmp_path)
    assert (
        s.key_vault_url == "https://example.vault.azure.net/" and s.key_vault_interactive is False
    )


def test_when_listing_is_not_permitted_the_known_secrets_are_fetched_by_name(
    tmp_path, monkeypatch, vault
):
    # DATABASE_URL and REDIS_URL are blanked by tests/conftest.py, and real environment variables win,
    # so this uses two other secret-like settings.
    fake = vault({"OPENAI-API-KEY": "k", "JIRA-API-TOKEN": "t"}, can_list=False)
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    s = settings(tmp_path)
    assert s.openai_api_key.get_secret_value() == "k"
    assert s.jira_api_token.get_secret_value() == "t"
    assert "LLM-MODEL" not in fake.fetched  # only the secret-like settings are tried


def test_load_secrets_returns_setting_names(tmp_path):
    found = load_secrets(
        FakeVault({"JIRA-API-TOKEN": "t", "LLM-MODEL": "m"}),
        ["jira_api_token", "llm_model", "other"],
    )
    assert found == {"jira_api_token": "t", "llm_model": "m"}


def test_the_interactive_option_is_passed_on(tmp_path, monkeypatch, vault):
    vault({})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    monkeypatch.setenv("KEY_VAULT_INTERACTIVE", "true")
    settings(tmp_path)
    assert vault.state["calls"] == [("https://example.vault.azure.net/", True)]


# ----------------------------------------------------------------------------------- failure


def test_an_unreachable_vault_falls_back_without_leaking_anything(tmp_path, monkeypatch, caplog):
    def broken(url, interactive=False, tenant_id=""):
        raise ConnectionError(f"could not reach {url} as admin@example.com")

    monkeypatch.setattr(keyvault, "open_secret_client", broken)
    monkeypatch.setenv("KEY_VAULT_URL", "https://private-name.vault.azure.net/")
    with caplog.at_level(logging.INFO):
        s = settings(tmp_path, "LLM_MODEL=dotenv-model\n")
    assert s.llm_model == "dotenv-model"
    assert "Key Vault unavailable" in caplog.text
    assert "private-name" not in caplog.text and "admin@example.com" not in caplog.text


def test_secret_values_are_never_logged(tmp_path, monkeypatch, vault, caplog):
    vault({"OPENAI-API-KEY": "sk-very-secret-value", "LLM-MODEL": "vault-model"})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    with caplog.at_level(logging.DEBUG):
        settings(tmp_path)
    assert "sk-very-secret-value" not in caplog.text and "vault-model" not in caplog.text


# ------------------------------------------------------------------------------- not signed in


class ClientAuthenticationError(Exception):
    """Same name as Azure's error for 'no usable credential'."""


class SignedOutVault(FakeVault):
    def list_properties_of_secrets(self):
        raise ClientAuthenticationError("no credential could be found")


def test_when_not_signed_in_it_stops_at_once_instead_of_trying_every_secret(
    tmp_path, monkeypatch, caplog
):
    vault = SignedOutVault({"OPENAI-API-KEY": "k"})
    monkeypatch.setattr(
        keyvault, "open_secret_client", lambda url, interactive=False, tenant_id="": vault
    )
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    with caplog.at_level(logging.INFO):
        s = settings(tmp_path, "LLM_MODEL=dotenv-model\n")
    assert s.llm_model == "dotenv-model"
    assert vault.fetched == []  # no per-secret retries after the sign-in failure
    assert caplog.text.count("Key Vault unavailable") == 1
    assert "ClientAuthenticationError" in caplog.text


# ------------------------------------------------------------------ default, then the browser


class Credential:
    def __init__(self, token=None, error=None):
        self.token, self.error, self.calls = token, error, 0

    def get_token(self, *scopes, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.token


def test_the_browser_is_never_opened_when_azures_default_credentials_work():
    made = []
    default = Credential(token="from-default")
    chain = keyvault.DefaultThenBrowser(default, lambda scopes, tenant_id="": made.append(scopes))
    assert chain.get_token("scope") == "from-default"
    assert made == []


def test_the_browser_signs_in_once_and_is_reused_when_nothing_else_works():
    made = []
    browser = Credential(token="from-browser")

    def make(scopes, tenant_id=""):
        made.append(scopes)
        return browser

    chain = keyvault.DefaultThenBrowser(Credential(error=ClientAuthenticationError("none")), make)
    assert chain.get_token("scope-a") == "from-browser"
    assert chain.get_token("scope-a") == "from-browser"
    assert made == [("scope-a",)] and browser.calls == 2  # created once, used twice


def test_other_errors_are_not_hidden_by_a_browser_sign_in():
    chain = keyvault.DefaultThenBrowser(
        Credential(error=ConnectionError("network down")),
        lambda scopes, tenant_id="": pytest.fail("no browser"),
    )
    with pytest.raises(ConnectionError):
        chain.get_token("scope")


def test_the_tenant_setting_reaches_the_sign_in(tmp_path, monkeypatch, vault):
    vault({})
    monkeypatch.setenv("KEY_VAULT_URL", "https://example.vault.azure.net/")
    monkeypatch.setenv("AZURE_TENANT_ID", "contoso.onmicrosoft.com")
    settings(tmp_path)
    assert vault.state["tenant"] == "contoso.onmicrosoft.com"
