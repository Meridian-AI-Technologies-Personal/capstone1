"""Remember confirmed answers, so a repeated question is not searched and generated again.

Only the same question matches (ignoring case, punctuation, spacing and a polite opening). Questions
that merely look alike are deliberately not matched: "sick leave" and "casual leave" differ by one
word and have different answers.

Only confirmed answers from a healthy search are stored. The cache lives in memory, so restarting
the app (needed after rebuilding the knowledge base) empties it, and entries also expire.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from app.core.kv import KV
from app.rag.confidence import Resolution, Verdict

log = logging.getLogger(__name__)

_POLITE_OPENING = re.compile(
    r"^(?:(?:hi|hello|hey|please|kindly|can you|could you|would you|tell me|let me know)\s+)+"
)


def cache_key(question: str) -> str:
    text = " ".join(re.findall(r"[a-z0-9']+", question.casefold().replace("’", "'")))
    return _POLITE_OPENING.sub("", text)


class CachedAnswers:
    """Wraps an answer service with a size-limited, expiring cache."""

    def __init__(
        self,
        service,
        size: int = 256,
        ttl: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        kv: KV | None = None,
        namespace: str = "",
    ) -> None:
        """With `kv` (Redis), entries are shared between app copies and survive a restart; they are
        kept apart per `namespace`, which should name the models used to write the answers."""
        self._service, self._size, self._ttl, self._clock = service, size, ttl, clock
        self._kv, self._namespace = kv, namespace
        self._entries: OrderedDict = OrderedDict()  # key -> (stored at, reply)
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def ask(self, question: str):
        key = cache_key(question)
        if reply := self._lookup(key):
            log.info("answer served from the cache")
            return dataclasses.replace(reply, milliseconds=0.0, reason="served from the cache")
        reply = self._service.ask(question)
        if reply.resolution is Resolution.ANSWER and not reply.degraded:
            self._store(key, reply)
        return reply

    def ask_more(self, *args, **kwargs):
        """Follow-ups depend on what was already told, so they are never cached."""
        return self._service.ask_more(*args, **kwargs)

    def _lookup(self, key: str):
        if self._kv is not None:
            return self._lookup_shared(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry and self._clock() - entry[0] < self._ttl:
                self._entries.move_to_end(key)
                self.hits += 1
                return entry[1]
            self._entries.pop(key, None)
            self.misses += 1
            return None

    def _shared_key(self, key: str) -> str:
        return f"answer:{self._namespace}:{hashlib.sha256(key.encode()).hexdigest()}"

    def _lookup_shared(self, key: str):
        try:
            raw = self._kv.get(self._shared_key(key))
            reply = reply_from_json(raw) if raw else None
        except Exception as error:  # a damaged or unreachable entry is just a miss
            log.warning("shared answer cache lookup failed (%s)", type(error).__name__)
            reply = None
        with self._lock:
            self.hits, self.misses = self.hits + bool(reply), self.misses + (reply is None)
        return reply

    def _store(self, key: str, reply) -> None:
        if not key or self._size <= 0 or self._ttl <= 0:
            return
        if self._kv is not None:
            try:
                self._kv.set(self._shared_key(key), reply_to_json(reply), self._ttl)
            except Exception as error:
                log.warning("shared answer cache store failed (%s)", type(error).__name__)
            return
        with self._lock:
            self._entries[key] = (self._clock(), reply)
            self._entries.move_to_end(key)
            while len(self._entries) > self._size:
                self._entries.popitem(last=False)


def reply_to_json(reply) -> str:
    data = dataclasses.asdict(reply)
    data["resolution"], data["verdict"] = reply.resolution.value, reply.verdict.value
    return json.dumps(data)


def reply_from_json(raw: str):
    from app.rag.service import Reply, Source  # imported late: the service module is heavy

    data = json.loads(raw)
    data["resolution"], data["verdict"] = Resolution(data["resolution"]), Verdict(data["verdict"])
    data["sources"] = tuple(Source(**source) for source in data["sources"])
    return Reply(**data)
