"""Heading-aware chunking with title and section-path prefix.

M2 (this milestone). The behaviour is pinned down by tests/unit/test_chunking.py and the
invariants in tests/integration/test_kb_invariants.py.

How a document becomes chunks
-----------------------------
    # Title                      <- dropped (it is the title, not content)
    intro text                   <- policy chunk, heading "Overview"
    ## Section                   <- policy chunk (text under the heading)
    ### Question?                <- faq chunk (question + answer)
    ## Frequently asked questions  <- no chunk of its own, only its ### entries
"""

from __future__ import annotations

import functools
import re
import uuid

import tiktoken

from app.rag.models import Chunk, Document

MAX_TOKENS = 450  # limit for the token_count of a chunk (counted on text_embed)
OVERLAP_RATIO = 0.12  # when a long section is split, carry about this share into the next chunk

# Never let the room for body text drop below this, even if the heading prefix is very long.
_MIN_BODY_TOKENS = 20


@functools.lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    """Load the tokenizer once. Loading is slow, counting is fast."""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Number of tiktoken `cl100k_base` tokens in `text` (the tokenizer text-embedding-3-small uses)."""
    return len(_encoding().encode(text))


# --------------------------------------------------------------------------------------------
# Splitting a long section into pieces
# --------------------------------------------------------------------------------------------


def _split_oversized_block(block: str, limit: int) -> list[str]:
    """Last resort: a single block (paragraph, table or list) is bigger than the limit.

    Cut it on sentence ends and line breaks, and pack those units up to the limit.
    """
    if count_tokens(block) <= limit:
        return [block]
    units = [u for u in re.split(r"(?<=[.!?])\s+|\n", block) if u.strip()]
    pieces: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip()
        if current and count_tokens(candidate) > limit:
            pieces.append(current)
            current = unit
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _pack_blocks(text: str, limit: int, overlap_ratio: float) -> list[str]:
    """Split `text` into pieces of at most `limit` tokens, with overlap between neighbours.

    A "block" is text between blank lines. A table or a numbered list has no blank lines inside
    it, so it is one block and is never cut (unless it alone exceeds the limit).
    """
    blocks: list[str] = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        if raw.strip():
            blocks.extend(_split_oversized_block(raw.strip(), limit))

    overlap_target = int(limit * overlap_ratio)
    pieces: list[str] = []
    current: list[str] = []  # blocks in the piece being built
    has_new_content = False  # False while `current` holds only blocks carried over as overlap

    for block in blocks:
        too_big = count_tokens("\n\n".join(current + [block])) > limit
        if current and has_new_content and too_big:
            pieces.append("\n\n".join(current))
            # Carry the last block(s) of this piece into the next one as overlap.
            carry: list[str] = []
            carried_tokens = 0
            for previous in reversed(current):
                carry.insert(0, previous)
                carried_tokens += count_tokens(previous)
                if carried_tokens >= overlap_target:
                    break
            # If the overlap plus the next block would not fit, drop overlap from the front.
            while carry and count_tokens("\n\n".join(carry + [block])) > limit:
                carry.pop(0)
            current = carry
            has_new_content = False
        current.append(block)
        has_new_content = True

    if current and has_new_content:
        pieces.append("\n\n".join(current))
    return pieces


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------


def chunk_document(
    doc: Document,
    max_tokens: int = MAX_TOKENS,
    overlap_ratio: float = OVERLAP_RATIO,
) -> list[Chunk]:
    """Split one document into chunks.

    Rules:
      1. Drop the leading "# Title" line of the body. It is the title, not content.
      2. Split on "## " headings. Text before the first "## " is kept as a policy chunk whose
         section heading is "Overview" (do not drop it).
      3. Inside each "## " section, every "### " entry becomes one `faq` chunk:
           heading        = the "## " heading text
           text_display   = "{question}\\n{answer}"
           section_path   = "{heading} > {question}"
         Text between a "## " heading and its first "### " becomes a `policy` chunk if it has
         content. A "## " heading with no content of its own (for example
         "## Frequently asked questions") produces no chunk.
      4. A `policy` chunk has text_display = the section text and section_path = the heading.
      5. For every chunk: text_embed = "{doc.title} > {heading}\\n\\n{text_display}".
         token_count = count_tokens(text_embed). Chunks must satisfy token_count <= max_tokens.
      6. If a policy section is too long, split it on block boundaries (paragraphs; a table or a
         list is one block and must not be cut). Start each following chunk with the last block(s)
         of the previous one, about `overlap_ratio` of the limit, so context carries over.
         A single block that alone exceeds the limit may be split on sentence or line boundaries.
      7. chunk_id is deterministic and unique within the document (include a running index).
         `uuid.uuid5` over "doc_id|section_path|index" works well.
      8. Copy doc_id, title, domain and topic. `origin` is doc.source.
    """
    # Rule 1: remove the "# Title" line at the very start.
    body = re.sub(r"\A\s*# [^\n]*\n?", "", doc.body.strip())

    chunks: list[Chunk] = []

    def add_chunk(kind: str, heading: str, section_path: str, text_display: str) -> None:
        # Rule 5 and 7. The running index (len(chunks)) keeps ids unique even if a question repeats.
        text_embed = f"{doc.title} > {heading}\n\n{text_display}"
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.doc_id}|{section_path}|{len(chunks)}"))
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                title=doc.title,
                domain=doc.domain,
                topic=doc.topic,
                kind=kind,
                section_path=section_path,
                text_display=text_display,
                text_embed=text_embed,
                token_count=count_tokens(text_embed),
                origin=doc.source,
            )
        )

    def add_policy(heading: str, text: str) -> None:
        text = text.strip()
        if not text:  # rule 3: a heading with no content of its own makes no chunk
            return
        # The heading prefix also counts toward the limit, so leave room for it (rule 5 and 6).
        prefix_tokens = count_tokens(f"{doc.title} > {heading}\n\n")
        room = max(max_tokens - prefix_tokens, _MIN_BODY_TOKENS)
        for piece in _pack_blocks(text, room, overlap_ratio):
            add_chunk("policy", heading, heading, piece)

    # Rule 2: split on "## " headings. The first piece is the intro (it has no heading).
    for section in re.split(r"^(?=## )", body, flags=re.MULTILINE):
        if section.startswith("## "):
            heading_line, _, rest = section.partition("\n")
            heading = heading_line[3:].strip()
        else:
            heading, rest = "Overview", section

        # Rule 3: split the section again on "### " entries. The first piece is the text before them.
        parts = re.split(r"^(?=### )", rest, flags=re.MULTILINE)
        add_policy(heading, parts[0])
        for entry in parts[1:]:
            question_line, _, answer = entry.partition("\n")
            question = question_line[4:].strip()
            answer = answer.strip()
            if answer:
                add_chunk("faq", heading, f"{heading} > {question}", f"{question}\n{answer}")

    return chunks


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    """Chunk many documents, preserving document order."""
    return [chunk for doc in docs for chunk in chunk_document(doc)]
