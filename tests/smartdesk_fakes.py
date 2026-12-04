"""Test doubles shared by the M3 tests. No network, no API key.

Imported as `smartdesk_fakes` (not `tests.fakes`): see the note in pyproject.toml.
"""

from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace

import httpx
import openai

_STOPWORDS = set(
    "how do i my the a to is and of in on for can what you your it an or if be are with".split()
)


class HashingEmbedder:
    """A fake embedder: a bag-of-words vector, hashed into 256 buckets and normalised.

    Texts that share words get similar vectors, so searches behave sensibly without any API.
    """

    model_name = "fake-hash-256"
    DIM = 256

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            if not text or not text.strip():
                raise ValueError("cannot embed an empty text")
            vector = [0.0] * self.DIM
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word in _STOPWORDS:
                    continue
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM
                vector[bucket] += 1.0
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            out.append([x / norm for x in vector])
        return out

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeOpenAIClient:
    """Stands in for `openai.OpenAI`. `script` lists, per call, an exception to raise or None.

    Responses come back in REVERSE order on purpose: the embedder must use each item's `index`.
    """

    def __init__(self, script=None, dim: int = 4) -> None:
        self.calls: list[list[str]] = []
        self._script = list(script or [])
        self._dim = dim
        self.embeddings = SimpleNamespace(create=self._create)

    def vector_for(self, text: str) -> list[float]:
        digest = hashlib.md5(text.encode()).digest()
        return [digest[i] / 255 for i in range(self._dim)]

    def _create(self, model, input):  # noqa: A002 - mirrors the OpenAI SDK's parameter name
        self.calls.append(list(input))
        attempt = len(self.calls) - 1
        if attempt < len(self._script) and self._script[attempt] is not None:
            raise self._script[attempt]
        data = [
            SimpleNamespace(index=i, embedding=self.vector_for(text))
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))


def api_error(kind: type, status: int = 429):
    """Build a real openai exception without any network."""
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    if kind is openai.APIConnectionError:
        return kind(request=request)
    return kind("simulated failure", response=httpx.Response(status, request=request), body=None)
