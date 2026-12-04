"""Typed settings loaded from environment variables (and the project's .env file).

Secrets are never hard-coded. `openai_api_key` is a SecretStr, so printing the settings object
shows "**********" instead of the key.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.keyvault import KeyVaultSource
from app.rag.confidence import Thresholds

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Defaults used when a variable is missing OR present but blank (as in a fresh copy of .env.example).
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_COLLECTION = "smartdesk_kb"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_LLM_MODEL = "gpt-4.1-mini"
DEFAULT_LLM_FALLBACK_MODEL = "gpt-4o-mini"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds variables for other milestones (Jira, LLM, ...)
    )

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        """Highest priority first: real environment variables, then Azure Key Vault, then .env."""

        def own_setting(name: str) -> str:  # where the vault itself is configured
            for source in (env_settings, dotenv_settings):
                value = source().get(name)
                if value not in (None, ""):
                    return str(value)
            return ""

        vault = KeyVaultSource(
            settings_cls,
            own_setting("key_vault_url"),
            own_setting("key_vault_interactive").casefold() in ("1", "true", "yes"),
            own_setting("azure_tenant_id"),
        )
        return init_settings, env_settings, vault, dotenv_settings, file_secret_settings

    openai_api_key: SecretStr = SecretStr("")
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_batch_size: int = 100
    embedding_cache_path: Path = Path("data/embedding_cache")
    chroma_path: Path = Path(".chroma")
    bm25_path: Path = Path(".bm25")  # a folder; the index file inside is bm25.json
    chroma_collection: str = DEFAULT_COLLECTION
    reranker_model: str = DEFAULT_RERANKER_MODEL
    rerank_candidates: int = 20  # how many fused candidates the reranker re-scores
    # Ticketing (Jira Cloud) and the local record of created tickets.
    jira_base_url: str = ""
    jira_user_email: str = ""
    jira_api_token: SecretStr = SecretStr("")
    jira_project_key: str = "SD"
    jira_issue_type: str = "Task"
    # Guardrails and caching. 0 turns each one off.
    rate_limit_per_minute: int = 20  # messages per conversation
    answer_cache_size: int = 256  # confirmed answers kept in memory
    answer_cache_ttl_seconds: float = 3600.0

    @field_validator(
        "rate_limit_per_minute", "answer_cache_size", "answer_cache_ttl_seconds", mode="before"
    )
    @classmethod
    def _blank_limit_means_default(cls, value: object, info) -> object:
        return (
            value
            if str("" if value is None else value).strip()
            else cls.model_fields[info.field_name].default
        )

    # Conversations survive a restart. Stored unencrypted in this file; delete it to forget them.
    persist_conversations: bool = True
    checkpoint_path: Path = Path("data/checkpoints.db")
    # Azure Key Vault (optional). When set, settings stored there as secrets named like the variable with
    # hyphens (OPENAI-API-KEY) are used instead of .env; real environment variables still win.
    key_vault_url: str = ""
    key_vault_interactive: bool = False  # sign in through a browser if no other credential is found
    azure_tenant_id: str = (
        ""  # the directory that owns the vault; needed for personal or guest accounts
    )

    # Shared services, both optional. Blank means the local equivalent: SQLite files and memory.
    # Postgres keeps conversations, ticket records and the token log; Redis keeps caches, rate limits
    # and the daily token count. Conversations are stored there unmasked, so treat the database as
    # you would the chat itself.
    database_url: SecretStr = SecretStr("")
    redis_url: SecretStr = SecretStr("")
    # Model tokens (input plus output) allowed per day, counted across all copies of the app when
    # Redis is set. Once reached, answers are replaced by ticket offers. 0 = no limit.
    daily_token_limit: int = 500_000

    # LangSmith tracing (hosted). Off unless both are set.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "smartdesk"
    langsmith_endpoint: str = ""
    langsmith_workspace_id: str = ""  # only some keys need it

    @field_validator(
        "persist_conversations",
        "checkpoint_path",
        "langsmith_tracing",
        "langsmith_project",
        "daily_token_limit",
        mode="before",
    )
    @classmethod
    def _blank_option_means_default(cls, value: object, info) -> object:
        if str("" if value is None else value).strip():
            return value
        return cls.model_fields[info.field_name].default

    # How tickets reach Jira: "rest" (API token) or "mcp" (Atlassian's hosted server, OAuth).
    jira_backend: str = "rest"
    mcp_token_path: Path = Path("data/mcp_oauth.json")
    sqlite_path: Path = Path("data/smartdesk.db")

    @field_validator("jira_project_key", mode="before")
    @classmethod
    def _blank_project_means_default(cls, value: object) -> object:
        return str(value or "").strip() or "SD"

    @field_validator("jira_backend", mode="before")
    @classmethod
    def _known_backend(cls, value: object) -> object:
        backend = str(value or "").strip().casefold() or "rest"
        if backend not in ("rest", "mcp"):
            raise ValueError("JIRA_BACKEND must be rest or mcp")
        return backend

    @field_validator("jira_issue_type", mode="before")
    @classmethod
    def _blank_issue_type_means_default(cls, value: object) -> object:
        return str(value or "").strip() or "Task"

    # Grounded answering (OpenAI chat models, using openai_api_key).
    llm_model: str = DEFAULT_LLM_MODEL
    llm_fallback_model: str = DEFAULT_LLM_FALLBACK_MODEL
    llm_timeout_seconds: float = 20.0

    @field_validator("llm_model", mode="before")
    @classmethod
    def _blank_llm_means_default(cls, value: object) -> object:
        return value if str(value or "").strip() else DEFAULT_LLM_MODEL

    @field_validator("llm_fallback_model", mode="before")
    @classmethod
    def _blank_fallback_means_default(cls, value: object) -> object:
        return value if str(value or "").strip() else DEFAULT_LLM_FALLBACK_MODEL

    # Escalation gate (M9), chosen by scripts/calibrate_confidence.py; see docs/eval/confidence.md.
    # They depend on the embedding model, the reranker model and k=5: recalibrate if those change.
    confidence_rerank_low: float = -3.80
    confidence_rerank_high: float = 4.88
    confidence_dense_low: float = 0.423
    confidence_dense_high: float = 0.692

    @property
    def confidence_thresholds(self) -> Thresholds:
        return Thresholds(
            rerank_low=self.confidence_rerank_low,
            rerank_high=self.confidence_rerank_high,
            dense_low=self.confidence_dense_low,
            dense_high=self.confidence_dense_high,
        )

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _blank_model_means_default(cls, value: object) -> object:
        return value if str(value or "").strip() else DEFAULT_EMBEDDING_MODEL

    @field_validator("chroma_collection", mode="before")
    @classmethod
    def _blank_collection_means_default(cls, value: object) -> object:
        return value if str(value or "").strip() else DEFAULT_COLLECTION

    @field_validator("reranker_model", mode="before")
    @classmethod
    def _blank_reranker_means_default(cls, value: object) -> object:
        return value if str(value or "").strip() else DEFAULT_RERANKER_MODEL

    @field_validator(
        "confidence_rerank_low",
        "confidence_rerank_high",
        "confidence_dense_low",
        "confidence_dense_high",
        mode="before",
    )
    @classmethod
    def _blank_threshold_means_default(cls, value: object, info) -> object:
        return (
            value
            if str("" if value is None else value).strip()
            else cls.model_fields[info.field_name].default
        )

    @field_validator(
        "embedding_cache_path",
        "chroma_path",
        "bm25_path",
        "sqlite_path",
        "mcp_token_path",
        mode="before",
    )
    @classmethod
    def _blank_path_means_default(cls, value: object, info) -> object:
        if str(value or "").strip():
            return value
        return cls.model_fields[info.field_name].default

    @model_validator(mode="after")
    def _thresholds_must_be_ordered(self) -> "Settings":
        self.confidence_thresholds  # raises at start-up if a low threshold is above its high one
        return self

    @model_validator(mode="after")
    def _anchor_relative_paths_to_the_project(self) -> "Settings":
        """Relative paths mean "relative to the project", not to whatever folder you ran from."""
        paths = ("embedding_cache_path", "chroma_path", "bm25_path", "sqlite_path")
        for name in (*paths, "mcp_token_path", "checkpoint_path"):
            path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, PROJECT_ROOT / path)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
