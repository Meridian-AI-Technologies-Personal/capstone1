"""Hybrid search (M5): vector search plus keyword search, merged with reciprocal rank fusion.

Why merge at all: each search finds things the other misses. Vector search understands a
paraphrase ("forgot my pw") but can blur an exact detail ("UDP port 51820"). BM25 does the
opposite. Their raw scores live on different scales (a cosine similarity near 0.5, a BM25 score
near 10), so they cannot be added. Reciprocal Rank Fusion sidesteps that by using only each
chunk's RANK in each list:

    rrf_score(chunk) = sum over lists of  1 / (k + rank)        (rank starts at 1, k = 60)

A chunk ranked well by BOTH searches beats one ranked first by only one of them.

Resilience: the vector search needs a live OpenAI call per query. If that fails after its
retries, the search falls back to BM25 alone and says so (`degraded=True`) instead of failing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from app.core.config import Settings, get_settings
from app.rag.bm25 import BM25Index
from app.rag.checks import check_domain, check_k
from app.rag.embedder import EmbeddingError
from app.rag.vector_store import VectorStoreUnavailable
from app.rag.models import RetrievedChunk
from app.rag.retriever import (
    BM25Retriever,
    DenseRetriever,
    bm25_file,
    make_embedder,
    make_store,
)
from app.rag.vector_store import IndexMismatchError

DEFAULT_CANDIDATES = 20  # how many results to take from EACH search before fusing
DEFAULT_RRF_K = 60  # the standard constant; larger values flatten the difference between ranks


class Searcher(Protocol):
    def search(
        self, query: str, k: int = ..., domain: str | None = ...
    ) -> list[RetrievedChunk]: ...


def rrf_scores(rankings: Sequence[Sequence[str]], k: int = DEFAULT_RRF_K) -> dict[str, float]:
    """Fuse ranked lists of chunk ids. Each list is best-first. Returns id -> fused score."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:  # a duplicate inside one list counts once, at its best rank
                continue
            seen.add(chunk_id)
            scores[chunk_id] += 1.0 / (k + rank)
    return dict(scores)


@dataclass(frozen=True)
class SearchOutcome:
    """What a hybrid search returns: the chunks, plus whether it ran in reduced mode."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    degraded: bool = False  # True when vector search was unavailable and only BM25 was used
    reason: str | None = None


class HybridRetriever:
    def __init__(
        self,
        dense: Searcher,
        bm25: Searcher,
        candidates: int = DEFAULT_CANDIDATES,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self._dense = dense
        self._bm25 = bm25
        self._candidates = check_k(candidates)
        self._rrf_k = check_k(rrf_k)

    def search(self, query: str, k: int = 5, domain: str | None = None) -> list[RetrievedChunk]:
        """Top `k` fused chunks. Use `search_detailed` when you need to know about degraded mode."""
        return self.search_detailed(query, k=k, domain=domain).chunks

    def search_detailed(self, query: str, k: int = 5, domain: str | None = None) -> SearchOutcome:
        if not query or not query.strip():
            raise ValueError("query is empty")
        check_k(k)
        check_domain(domain)

        # Keyword search first: it is local and cannot fail on the network.
        bm25_hits = self._bm25.search(query, k=self._candidates, domain=domain)

        degraded_reason = None
        try:
            dense_hits = self._dense.search(query, k=self._candidates, domain=domain)
        except (EmbeddingError, VectorStoreUnavailable) as error:
            # Only an unreachable service (embeddings or the vector database: outage, rate limit
            # after retries, missing key) degrades the search. A broken or mismatched INDEX is a
            # configuration bug and must stay loud.
            dense_hits = []
            degraded_reason = f"vector search unavailable ({error}); used keyword search only"

        dense_by_id = {hit.chunk.chunk_id: (rank, hit) for rank, hit in enumerate(dense_hits, 1)}
        bm25_by_id = {hit.chunk.chunk_id: (rank, hit) for rank, hit in enumerate(bm25_hits, 1)}
        fused = rrf_scores(
            [[h.chunk.chunk_id for h in dense_hits], [h.chunk.chunk_id for h in bm25_hits]],
            k=self._rrf_k,
        )

        never = float("inf")

        def order(chunk_id: str) -> tuple:
            # Best fused score first. Ties: better vector rank, then better keyword rank. Fully
            # deterministic, so the same query always gives the same order.
            dense_rank = dense_by_id.get(chunk_id, (never, None))[0]
            bm25_rank = bm25_by_id.get(chunk_id, (never, None))[0]
            return (-fused[chunk_id], dense_rank, bm25_rank, chunk_id)

        results = []
        for chunk_id in sorted(fused, key=order)[:k]:
            dense_hit = dense_by_id.get(chunk_id, (None, None))[1]
            bm25_hit = bm25_by_id.get(chunk_id, (None, None))[1]
            source = dense_hit or bm25_hit
            results.append(
                RetrievedChunk(
                    chunk=source.chunk,
                    dense_score=dense_hit.dense_score if dense_hit else None,
                    bm25_score=bm25_hit.bm25_score if bm25_hit else None,
                    rrf_score=fused[chunk_id],
                )
            )
        return SearchOutcome(
            chunks=results, degraded=degraded_reason is not None, reason=degraded_reason
        )


def ensure_same_chunks(vector_ids: frozenset[str], keyword_ids: frozenset[str]) -> None:
    """The two indexes must describe exactly the same chunks, or fusion matches the wrong things."""
    if vector_ids == keyword_ids:
        return
    only_vector = len(vector_ids - keyword_ids)
    only_keyword = len(keyword_ids - vector_ids)
    raise IndexMismatchError(
        "the vector index and the BM25 index were built from different chunks "
        f"({only_vector} only in the vector index, {only_keyword} only in BM25). "
        "Rebuild both together: python -m scripts.build_kb"
    )


def open_hybrid_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Open both saved indexes, check they match, and return the hybrid retriever."""
    settings = settings or get_settings()
    store = make_store(settings)
    keyword_index = BM25Index.load(bm25_file(settings))
    ensure_same_chunks(store.ids(), keyword_index.chunk_ids)
    return HybridRetriever(
        dense=DenseRetriever(store, make_embedder(settings)),
        bm25=BM25Retriever(keyword_index),
    )
