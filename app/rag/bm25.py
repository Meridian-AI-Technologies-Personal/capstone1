"""BM25 keyword index: the second half of hybrid search.

Dense (vector) search finds meaning. BM25 finds the exact words. It is strongest where embeddings
are weakest: a specific number, code or name such as "51820", "Rs 500" or "80C". It needs no API
and no network, so it also keeps working when OpenAI is down.

The tokenizer below is used both when the index is built and when a query is searched. If those
two ever differ, scores silently go wrong, so there is exactly one `tokenize` function.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from app.rag.checks import check_domain, check_k
from app.rag.models import Chunk
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError

INDEX_FILENAME = "bm25.json"

# Common words that carry no search signal. Deliberately NOT included: "no", numbers and short
# terms like "ic", "vpn", "ext": in this knowledge base they often carry the whole answer.
STOPWORDS = frozenset(
    "a an the of to in on for and or is are be do does did can i my me we you your it its at by "
    "with as that this there their they from not any will should would about which what how who "
    "why when if am was were been has have had so than then".split()
)


# Describes the splitting and folding rules in `tokenize`. Change this text if you change those
# rules. (The stopword list does not need a manual bump: it is hashed into the version below.)
_TOKENIZER_RULES = "split=[a-z0-9]+;fold=trailing-s-len>3-not-ss;v1"


def tokenizer_fingerprint(stopwords: frozenset[str]) -> str:
    """A short hash of everything that decides how text is tokenized.

    Stored inside every saved index. If the rules or the stopword list change, the fingerprint
    changes, and an index built the old way is refused instead of being searched with new rules.
    """
    material = _TOKENIZER_RULES + "|" + " ".join(sorted(stopwords))
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:10]


TOKENIZER_VERSION = tokenizer_fingerprint(STOPWORDS)


def _fold_plural(word: str) -> str:
    """licences -> licence, passwords -> password. Leaves "access", "ids" (3 letters) and numbers."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split into letters and digits, drop stopwords, fold simple plurals."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_fold_plural(word) for word in words if word not in STOPWORDS]


class BM25Index:
    """BM25 over the `text_embed` of each chunk (so title and heading words count too)."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build a BM25 index from zero chunks")
        self._chunks = list(chunks)
        self._bm25 = BM25Okapi([tokenize(chunk.text_embed) for chunk in self._chunks])

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunk_ids(self) -> frozenset[str]:
        """Every chunk id in this index. Used to check it matches the vector index."""
        return frozenset(chunk.chunk_id for chunk in self._chunks)

    def search(
        self, query: str, k: int = 5, domain: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Best `k` chunks as (chunk, BM25 score), highest first.

        Chunks sharing no word with the query score 0 and are not returned, so a query with no
        keyword overlap gives an empty list (fewer than `k` results is normal).
        """
        check_k(k)
        check_domain(domain)
        tokens = tokenize(query)
        if not tokens:  # nothing but stopwords, or no letters or digits at all
            return []
        scores = self._bm25.get_scores(tokens)
        candidates = [
            index
            for index, chunk in enumerate(self._chunks)
            if scores[index] > 0 and (domain is None or chunk.domain == domain)
        ]
        # Ties break on the original position, so results are identical on every run.
        candidates.sort(key=lambda index: (-scores[index], index))
        return [(self._chunks[index], float(scores[index])) for index in candidates[:k]]

    # -- persistence --------------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Write the chunks as JSON. Tokens are recomputed on load, so they can never be stale."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": 1,
            "tokenizer_version": TOKENIZER_VERSION,
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)  # atomic: a crash never leaves a half-written index

    @classmethod
    def load(cls, path: Path | str) -> "BM25Index":
        path = Path(path)
        if not path.exists():
            raise IndexNotBuiltError(
                f"BM25 index not found at {path}. Build it with: python -m scripts.build_kb"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
                raise ValueError("unexpected structure")
        except (ValueError, OSError) as error:  # JSONDecodeError is a ValueError
            raise IndexMismatchError(
                f"the BM25 index at {path} is unreadable ({error}). Rebuild: python -m scripts.build_kb"
            ) from error
        if payload.get("tokenizer_version") != TOKENIZER_VERSION:
            raise IndexMismatchError(
                f"the BM25 index was built with tokenizer {payload.get('tokenizer_version')!r} "
                f"but this code uses {TOKENIZER_VERSION!r}. Rebuild: python -m scripts.build_kb"
            )
        try:
            chunks = [Chunk(**fields) for fields in payload["chunks"]]
        except TypeError as error:  # a field was added, removed or renamed since it was saved
            raise IndexMismatchError(
                f"the BM25 index at {path} does not match the current Chunk fields ({error}). "
                "Rebuild: python -m scripts.build_kb"
            ) from error
        return cls(chunks)
