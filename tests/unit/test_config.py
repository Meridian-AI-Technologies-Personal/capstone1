"""Settings tests. `_env_file=None` keeps the developer's real .env out of the tests."""

from pathlib import Path

from app.core.config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT, Settings


def clean_env(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "EMBEDDING_MODEL",
        "CHROMA_PATH",
        "EMBEDDING_CACHE_PATH",
        "CHROMA_COLLECTION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_nothing_is_set(monkeypatch):
    clean_env(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL == "text-embedding-3-small"
    assert settings.openai_api_key.get_secret_value() == ""


def test_blank_values_fall_back_to_defaults(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EMBEDDING_MODEL", "")  # as in a fresh copy of .env.example
    monkeypatch.setenv("CHROMA_PATH", "")
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.chroma_path == PROJECT_ROOT / ".chroma"


def test_relative_paths_are_anchored_to_the_project(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("CHROMA_PATH", "./some/where")
    settings = Settings(_env_file=None)
    assert settings.chroma_path.is_absolute()
    assert settings.chroma_path.parts[-2:] == ("some", "where")
    assert PROJECT_ROOT in settings.chroma_path.parents


def test_absolute_paths_are_kept(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    assert Settings(_env_file=None).chroma_path == Path(tmp_path)


def test_the_key_is_read_from_the_environment_and_never_printed(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-value")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key.get_secret_value() == "sk-test-secret-value"
    assert "sk-test-secret-value" not in repr(settings)
    assert "sk-test-secret-value" not in str(settings)
