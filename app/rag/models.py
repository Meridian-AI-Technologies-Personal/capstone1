"""Plain data types shared by the ingestion and retrieval code.

Kept in their own module so ingest.py and chunking.py can both import them without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

# The four knowledge-base domains. Used to validate search filters: an unknown domain must be an
# error, because "no results" would look like "the KB has no answer" and wrongly trigger a ticket.
DOMAINS = ("IT", "HR", "Onboarding", "Payroll")


@dataclass(frozen=True)
class Document:
    """One knowledge-base file after its front matter has been parsed."""

    doc_id: str  # front matter `id`, for example "IT-01"
    title: str  # front matter `title`
    domain: str  # "IT", "HR", "Onboarding" or "Payroll"
    topic: str
    source: str  # front matter `source` (provenance string)
    body: str  # everything after the front matter, leading and trailing whitespace stripped
    path: str  # where it was read from, used in error messages


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a search, with every score that produced its rank.

    A score is None when that stage did not run (for example `bm25_score` is None for a
    dense-only search). The escalation logic in a later milestone reads `rerank_score`.
    """

    chunk: "Chunk"
    dense_score: float | None = None  # cosine similarity, higher is closer (1.0 = identical)
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document."""

    chunk_id: str  # deterministic: same input always gives the same id
    doc_id: str
    title: str  # document title
    domain: str
    topic: str
    kind: str  # "faq" (one ### question and its answer) or "policy" (a ## section or intro text)
    section_path: str  # "Section heading" or, for faq chunks, "Section heading > Question"
    text_display: str  # what the LLM and the user see (no title prefix)
    text_embed: (
        str  # what gets embedded and BM25-indexed: "{title} > {section heading}\n\n{text_display}"
    )
    token_count: int  # tokens in text_embed, counted with tiktoken cl100k_base
    origin: str  # the document's `source` string, passed through
