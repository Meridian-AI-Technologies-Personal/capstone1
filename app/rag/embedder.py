"""Turn text into vectors with OpenAI `text-embedding-3-small`.

Three jobs besides calling the API, each one a requirement of the project:
  * batching   : one request per ~100 texts, not one per text;
  * retries    : transient failures (rate limit, timeout, 5xx) are retried with backoff;
  * caching    : a vector is computed once per (model, text) and stored on disk, so rebuilding
                 the index or re-running an evaluation costs nothing and works offline.

The rest of the code depends on the small `Embedder` protocol, never on the OpenAI SDK, so tests
can use a fake and a different provider can be swapped in later.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import openai
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)

DEFAULT_MODEL = "text-embedding-3-small"

# Errors worth retrying: the request was fine, the service was busy or the network hiccuped.
# (APITimeoutError is a subclass of APIConnectionError.)
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)


class EmbeddingError(RuntimeError):
    """Embedding failed in a way the caller should show to the user or fix (key, quota, outage)."""


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# --------------------------------------------------------------------------------------------
# Disk cache
# --------------------------------------------------------------------------------------------


def cache_key(model: str, text: str) -> str:
    """Same text under a different model must not share a cache entry."""
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    """A tiny SQLite key-value store: sha256(model + text) -> JSON list of floats."""

    def __init__(self, directory: Path | None = None) -> None:
        if directory is None:
            location = ":memory:"
        else:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            location = str(directory / "embeddings.sqlite")
        self._lock = threading.Lock()
        self._db = sqlite3.connect(location, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
        )
        self._db.commit()

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        keys = list(keys)
        with self._lock:
            for start in range(0, len(keys), 500):  # stay under SQLite's variable limit
                part = keys[start : start + 500]
                marks = ",".join("?" * len(part))
                rows = self._db.execute(
                    f"SELECT key, vector FROM embeddings WHERE key IN ({marks})", part
                ).fetchall()
                found.update({key: json.loads(vector) for key, vector in rows})
        return found

    def put_many(self, items: dict[str, list[float]]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                [(key, json.dumps(vector)) for key, vector in items.items()],
            )
            self._db.commit()

    def items(self):
        """Every cached (key, vector), for copying into another cache."""
        with self._lock:
            rows = self._db.execute("SELECT key, vector FROM embeddings").fetchall()
        return ((key, json.loads(vector)) for key, vector in rows)

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --------------------------------------------------------------------------------------------
# The OpenAI embedder
# --------------------------------------------------------------------------------------------


@dataclass
class EmbedStats:
    cache_hits: int = 0  # unique texts served from the cache
    api_calls: int = 0  # HTTP requests made (retries not counted)
    api_texts: int = 0  # unique texts sent to the API


class OpenAIEmbedder:
    def __init__(
        self,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        *,
        batch_size: int = 100,
        cache: EmbeddingCache | None = None,
        client: object | None = None,
        max_attempts: int = 5,
        wait: object | None = None,
    ) -> None:
        """`client` and `wait` exist for tests (a fake client, and no sleeping between retries)."""
        self.model_name = model
        self.stats = EmbedStats()
        self._api_key = api_key
        self._batch_size = batch_size
        self._cache = cache
        self._client = client
        self._max_attempts = max_attempts
        self._retrying = Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait if wait is not None else wait_exponential(multiplier=1, min=1, max=20),
            retry=retry_if_exception_type(RETRYABLE),
            reraise=True,
        )

    # -- public API ---------------------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order. Identical texts are embedded once."""
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("cannot embed an empty text")

        keys = [cache_key(self.model_name, text) for text in texts]
        # `is not None`, never plain truthiness: EmbeddingCache defines __len__, so an EMPTY cache
        # would count as False and the first run would silently never save anything.
        use_cache = self._cache is not None
        vectors: dict[str, list[float]] = {}
        if use_cache:
            try:
                vectors = self._cache.get_many(set(keys))
            except Exception as error:  # a cache outage only costs a repeated request
                log.warning("embedding cache unreadable, asking the API (%s)", type(error).__name__)
                use_cache = False
        self.stats.cache_hits += len(vectors)

        # Unique texts that are not cached yet, in first-seen order.
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in vectors:
                missing.setdefault(key, text)

        items = list(missing.items())
        for start in range(0, len(items), self._batch_size):
            batch = items[start : start + self._batch_size]
            batch_vectors = self._request([text for _, text in batch])
            fresh = {key: vector for (key, _), vector in zip(batch, batch_vectors)}
            vectors.update(fresh)
            if use_cache:
                try:
                    self._cache.put_many(fresh)  # saved per batch, so a crash loses little work
                except Exception as error:
                    log.warning("embedding cache not saved (%s)", type(error).__name__)

        return [vectors[key] for key in keys]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # -- internals ----------------------------------------------------------------------------

    def _get_client(self) -> object:
        """Create the OpenAI client only when a request is really needed.

        A fully cached run (rebuilding the index, re-running an evaluation) therefore works
        without a key and without a network.
        """
        if self._client is None:
            if not self._api_key:
                raise EmbeddingError(
                    "OPENAI_API_KEY is not set, and some texts are not in the embedding cache. "
                    "Add OPENAI_API_KEY=... to your .env file."
                )
            # max_retries=0: we retry ourselves (below), so attempts are counted and visible.
            self._client = openai.OpenAI(api_key=self._api_key, max_retries=0, timeout=30.0)
        return self._client

    def _request(self, batch: list[str]) -> list[list[float]]:
        client = self._get_client()
        self.stats.api_calls += 1
        self.stats.api_texts += len(batch)
        try:
            response = self._retrying(
                lambda: client.embeddings.create(model=self.model_name, input=batch)
            )
        except RETRYABLE as error:
            raise EmbeddingError(
                f"OpenAI embeddings failed after {self._max_attempts} attempts: {error}"
            ) from error
        except openai.AuthenticationError as error:
            raise EmbeddingError(
                f"OpenAI rejected the API key. Check OPENAI_API_KEY. ({error})"
            ) from error
        except openai.OpenAIError as error:
            raise EmbeddingError(f"OpenAI rejected the embeddings request: {error}") from error

        data = sorted(response.data, key=lambda item: item.index)  # do not trust the order
        if len(data) != len(batch):
            raise EmbeddingError(f"asked for {len(batch)} embeddings, got {len(data)}")
        return [[float(x) for x in item.embedding] for item in data]
