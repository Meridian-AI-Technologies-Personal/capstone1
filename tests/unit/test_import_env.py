"""The .env to Key Vault import script: which settings become secrets, and that nothing leaks."""

from app.core.config import Settings
from scripts.import_env_to_keyvault import secrets_from_env_file

FIELDS = list(Settings.model_fields)

ENV = """\
OPENAI_API_KEY=sk-test-value
JIRA_API_TOKEN=token-value
JIRA_BACKEND=mcp
JIRA_PROJECT_KEY=HELP
LLM_MODEL=
SQLITE_PATH=./data/smartdesk.db
CHECKPOINT_PATH=./data/checkpoints.db
KEY_VAULT_URL=https://example.vault.azure.net/
JIRA_MCP_API_TOKEN=an-unused-leftover
SOMETHING_ELSE=1
"""


def read(tmp_path, **options):
    path = tmp_path / ".env"
    path.write_text(ENV, encoding="utf-8")
    return secrets_from_env_file(path, FIELDS, **options)


def test_known_settings_become_secrets_with_hyphenated_names(tmp_path):
    found = read(tmp_path)
    assert found["OPENAI-API-KEY"] == "sk-test-value"
    assert found["JIRA-API-TOKEN"] == "token-value"
    assert found["JIRA-PROJECT-KEY"] == "HELP"


def test_blank_unknown_machine_specific_and_vault_settings_are_left_out(tmp_path):
    found = read(tmp_path)
    assert not {"LLM-MODEL", "SQLITE-PATH", "CHECKPOINT-PATH", "KEY-VAULT-URL"} & set(found)
    assert not {"JIRA-MCP-API-TOKEN", "SOMETHING-ELSE"} & set(found)


def test_named_settings_can_be_skipped(tmp_path):
    found = read(tmp_path, skip=("JIRA_BACKEND", "jira-api-token"))
    assert "JIRA-BACKEND" not in found and "JIRA-API-TOKEN" not in found
    assert "OPENAI-API-KEY" in found
