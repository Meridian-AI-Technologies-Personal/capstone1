"""Cross-encoder reranking (M6): re-score the best candidates with a model that reads the query
and the chunk TOGETHER.

Why a second stage: the first stage (dense + BM25) compares a query with each chunk
independently. That is fast, so it can scan every chunk, but it is a rough judgement. A
cross-encoder feeds "[query] + [chunk]" through one model and outputs a relevance score, which is
much sharper but too slow to run on all 519 chunks. So the standard recipe is: retrieve about 20
candidates cheaply, then rerank only those.

What the score is: the model's raw output (a "logit"), not a probability. Roughly +8 means a
strong match, 0 is borderline and -6 or lower means unrelated. We keep the raw value so no
information is lost. The escalation logic (a later milestone) compares it with a threshold that
is calibrated on the golden set.

Measured on this knowledge base (72 answerable queries and 16 gap queries): the top-1 rerank score
had a median of about +8 for answerable queries and about -6.4 for gap queries. Reranking did not
improve document-level ranking on this easy benchmark. Its value here is that confidence signal.
"""

from __future__ import annotations

import dataclasses
import os
import threading
from typing import Protocol, Sequence

from langsmith import traceable

from app.core.config import DEFAULT_RERANKER_MODEL, Settings, get_settings
from app.rag.checks import check_domain, check_k
from app.rag.hybrid import HybridRetriever, SearchOutcome, open_hybrid_retriever
from app.rag.models import RetrievedChunk

DEFAULT_CANDIDATES = 20  # how many fused candidates are handed to the reranker


class RerankerError(RuntimeError):
    """The reranker could not load or could not score. Callers fall back to the fused order."""


class Scorer(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderScorer:
    """Scores (query, text) pairs with a sentence-transformers cross-encoder, on the CPU.

    The model is loaded the first time it is needed, not when the object is created, so importing
    the app and running tests stay fast. The first ever load downloads about 90 MB from Hugging
    Face (it took about a minute here); later loads come from the local cache in a second or two.
    Call `warm_up()` at application start so the first user question does not pay for the load.
    """

    def __init__(
        self, model_name: str = DEFAULT_RERANKER_MODEL, batch_size: int = 32, device: str = "cpu"
    ):
        self.model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        self._load()

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        model = self._load()
        try:
            scores = model.predict(
                [(query, text) for text in texts],
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        except Exception as error:  # the model library can raise many kinds of errors
            raise RerankerError(f"reranker failed while scoring: {error}") from error
        return [float(score) for score in scores]

    def _load(self):
        with self._lock:
            if self._model is None:
                # On Windows without Developer Mode, Hugging Face prints a harmless symlink warning.
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                try:
                    from sentence_transformers import CrossEncoder  # heavy import, kept lazy

                    self._model = CrossEncoder(self.model_name, device=self._device)
                except Exception as error:
                    raise RerankerError(
                        f"could not load the reranker model {self.model_name!r}: {error}. "
                        "The first use downloads about 90 MB, so check your internet connection."
                    ) from error
            return self._model


class Reranker:
    """Reorders candidates by the scorer's relevance score and keeps the best `k`."""

    def __init__(self, scorer: Scorer) -> None:
        self._scorer = scorer

    def warm_up(self) -> None:
        """Load the model now (if the scorer has one) so the first real query is not slow."""
        load = getattr(self._scorer, "warm_up", None)
        if load is not None:
            load()

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], k: int = 5
    ) -> list[RetrievedChunk]:
        """Return up to `k` candidates, best first, each with `rerank_score` filled in.

        The other scores (dense, BM25, fused) are kept, so one result shows everything that
        produced its rank. Equal scores keep their incoming order, so output is deterministic.
        """
        if not query or not query.strip():
            raise ValueError("query is empty")
        check_k(k)
        if not candidates:
            return []

        # Score the same text that was embedded: it carries the document title and section
        # heading, which helps the model judge relevance (and separated gap queries slightly
        # better than the bare text in our measurements).
        scores = self._scorer.score(query.strip(), [c.chunk.text_embed for c in candidates])
        if len(scores) != len(candidates):
            raise RerankerError(f"scored {len(scores)} of {len(candidates)} candidates")

        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        return [dataclasses.replace(candidates[i], rerank_score=scores[i]) for i in order[:k]]


def _summarise_search(outcome) -> dict:
    """What a trace keeps of a search: which sections came back, and their scores."""
    return {
        "degraded": outcome.degraded,
        "chunks": [
            {
                "doc": hit.chunk.doc_id,
                "section": hit.chunk.section_path,
                "rerank": hit.rerank_score,
                "dense": hit.dense_score,
                "bm25": hit.bm25_score,
            }
            for hit in outcome.chunks
        ],
    }


class RerankingRetriever:
    """The full retrieval pipeline: hybrid search, then rerank. This is what the agent will use."""

    def __init__(
        self, base: HybridRetriever, reranker: Reranker, candidates: int = DEFAULT_CANDIDATES
    ):
        self._base = base
        self._reranker = reranker
        self._candidates = check_k(candidates)

    def warm_up(self) -> None:
        self._reranker.warm_up()

    def search(self, query: str, k: int = 5, domain: str | None = None) -> list[RetrievedChunk]:
        return self.search_detailed(query, k=k, domain=domain).chunks

    @traceable(
        run_type="retriever", name="hybrid search and rerank", process_outputs=_summarise_search
    )
    def search_detailed(self, query: str, k: int = 5, domain: str | None = None) -> SearchOutcome:
        if not query or not query.strip():
            raise ValueError("query is empty")
        check_k(k)
        check_domain(domain)

        outcome = self._base.search_detailed(query, k=max(self._candidates, k), domain=domain)
        reasons = [outcome.reason] if outcome.reason else []
        try:
            chunks = self._reranker.rerank(query, outcome.chunks, k=k)
        except RerankerError as error:
            # Reranking sharpens the order but is not essential: keep the fused order and say so.
            chunks = outcome.chunks[:k]
            reasons.append(f"reranker unavailable ({error}); kept the hybrid order")
        return SearchOutcome(
            chunks=chunks, degraded=bool(reasons), reason="; ".join(reasons) or None
        )


def open_reranking_retriever(settings: Settings | None = None) -> RerankingRetriever:
    """Open everything: both indexes, the embedder and the reranker model (loaded lazily)."""
    settings = settings or get_settings()
    return RerankingRetriever(
        base=open_hybrid_retriever(settings),
        reranker=Reranker(CrossEncoderScorer(settings.reranker_model)),
        candidates=settings.rerank_candidates,
    )
