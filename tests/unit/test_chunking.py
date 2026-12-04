"""M2 tests: heading-aware chunking. Documents are built in memory so these never read kb/raw."""

from app.rag.chunking import MAX_TOKENS, chunk_document, chunk_documents, count_tokens
from app.rag.models import Document


def make_doc(body: str, doc_id: str = "T-01", source: str = "synthetic (LLM-authored)") -> Document:
    return Document(
        doc_id=doc_id,
        title="Test Policy",
        domain="IT",
        topic="testing",
        source=source,
        body=body.strip(),
        path="memory",
    )


def paragraphs(count: int, words: int = 8) -> str:
    """Distinct paragraphs, each starting with a unique marker like 'Marker07'.

    With the default of 8 words a paragraph is about 40 tokens, so several fit in a 200-token
    chunk and the overlap rule has room to work.
    """
    return "\n\n".join(
        f"Marker{i:02d} " + " ".join(f"word{i}x{j}" for j in range(words)) for i in range(count)
    )


# --- token counting -------------------------------------------------------------------------


def test_count_tokens_matches_cl100k():
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0


# --- FAQ chunks -----------------------------------------------------------------------------


FAQ_DOC = """
# Test Policy

## Frequently asked questions

### How do I do the first thing?
Do the first thing like this.

### How do I do the second thing?
Do the second thing like that.
"""


def test_each_faq_entry_is_one_chunk():
    chunks = chunk_document(make_doc(FAQ_DOC))
    assert [c.kind for c in chunks] == ["faq", "faq"]
    first = chunks[0]
    assert "How do I do the first thing?" in first.text_display
    assert "Do the first thing like this." in first.text_display
    assert "second thing" not in first.text_display


def test_faq_text_embed_has_title_and_section_prefix():
    first = chunk_document(make_doc(FAQ_DOC))[0]
    assert first.text_embed.startswith("Test Policy > Frequently asked questions\n\n")
    assert "How do I do the first thing?" in first.text_embed
    assert "Do the first thing like this." in first.text_embed


def test_faq_section_path_ends_with_the_question():
    first = chunk_document(make_doc(FAQ_DOC))[0]
    assert first.section_path == "Frequently asked questions > How do I do the first thing?"


def test_faq_heading_alone_produces_no_chunk():
    chunks = chunk_document(make_doc(FAQ_DOC))
    assert not [c for c in chunks if c.kind == "policy"]


def test_theme_heading_with_direct_questions_has_no_policy_chunk():
    body = "# T\n\n## Some theme\n\n### A question?\nAn answer."
    chunks = chunk_document(make_doc(body))
    assert [c.kind for c in chunks] == ["faq"]
    assert chunks[0].section_path == "Some theme > A question?"


# --- policy chunks and structure -------------------------------------------------------------


def test_title_line_is_not_a_chunk():
    body = "# Test Policy\n\n## Section A\n\nSome content in section A."
    chunks = chunk_document(make_doc(body))
    assert len(chunks) == 1
    assert not any(c.text_display.lstrip().startswith("# ") for c in chunks)


def test_intro_text_before_first_heading_is_kept():
    body = (
        "# Test Policy\n\nThis introduction explains the purpose.\n\n## Section A\n\nSection text."
    )
    chunks = chunk_document(make_doc(body))
    assert len(chunks) == 2
    intro = chunks[0]
    assert intro.kind == "policy"
    assert intro.section_path == "Overview"
    assert "introduction explains the purpose" in intro.text_display
    assert intro.text_embed.startswith("Test Policy > Overview\n\n")


def test_policy_section_is_one_chunk_with_heading_prefix():
    body = "# Test Policy\n\n## Password rules\n\nUse at least 14 characters."
    (chunk,) = chunk_document(make_doc(body))
    assert chunk.kind == "policy"
    assert chunk.section_path == "Password rules"
    assert chunk.text_display == "Use at least 14 characters."
    assert chunk.text_embed == "Test Policy > Password rules\n\nUse at least 14 characters."


def test_section_text_before_questions_becomes_its_own_policy_chunk():
    body = "# T\n\n## Topic\n\nLead-in text.\n\n### A question?\nAn answer."
    chunks = chunk_document(make_doc(body))
    assert [c.kind for c in chunks] == ["policy", "faq"]
    assert chunks[0].text_display == "Lead-in text."


def test_empty_sections_are_skipped():
    body = "# T\n\n## Empty\n\n## Real\n\nReal content here."
    chunks = chunk_document(make_doc(body))
    assert [c.section_path for c in chunks] == ["Real"]


def test_metadata_is_copied_from_the_document():
    doc = make_doc(FAQ_DOC, doc_id="IT-99", source="hf:example (adapted)")
    chunk = chunk_document(doc)[0]
    assert (chunk.doc_id, chunk.title, chunk.domain, chunk.topic) == (
        "IT-99",
        "Test Policy",
        "IT",
        "testing",
    )
    assert chunk.origin == "hf:example (adapted)"


# --- token limits and splitting --------------------------------------------------------------


def test_token_count_is_counted_on_text_embed():
    for chunk in chunk_document(make_doc(FAQ_DOC)):
        assert chunk.token_count == count_tokens(chunk.text_embed)


def test_long_section_is_split_within_the_limit():
    limit = 200
    doc = make_doc("# T\n\n## Long section\n\n" + paragraphs(40))
    chunks = chunk_document(doc, max_tokens=limit)
    assert len(chunks) > 1
    assert all(c.token_count <= limit for c in chunks)
    assert all(c.kind == "policy" and c.section_path == "Long section" for c in chunks)
    # Nothing is lost: every paragraph marker appears in at least one chunk.
    joined = "\n".join(c.text_display for c in chunks)
    assert all(f"Marker{i:02d}" in joined for i in range(40))


def test_consecutive_chunks_overlap():
    doc = make_doc("# T\n\n## Long section\n\n" + paragraphs(40))
    chunks = chunk_document(doc, max_tokens=200)

    def markers(chunk):
        return {f"Marker{i:02d}" for i in range(40) if f"Marker{i:02d}" in chunk.text_display}

    for earlier, later in zip(chunks, chunks[1:]):
        assert markers(earlier) & markers(later), "no shared paragraph between neighbouring chunks"


def test_table_is_never_split():
    rows = "\n".join(f"| Row{i} | value {i} | note {i} |" for i in range(6))
    table = "| Name | Value | Note |\n|---|---|---|\n" + rows
    body = "# T\n\n## Section\n\n" + paragraphs(8) + "\n\n" + table + "\n\n" + paragraphs(3)
    chunks = chunk_document(make_doc(body), max_tokens=200)
    holding_table = [c for c in chunks if "| Row0 |" in c.text_display]
    assert holding_table, "table content went missing"
    for chunk in holding_table:
        assert all(f"| Row{i} |" in chunk.text_display for i in range(6)), "table was cut in half"


def test_default_limit_is_450_and_respected_for_realistic_sections():
    assert MAX_TOKENS == 450
    doc = make_doc("# T\n\n## Big\n\n" + paragraphs(60, words=30))
    assert all(c.token_count <= 450 for c in chunk_document(doc))


# --- identifiers ----------------------------------------------------------------------------


def test_chunk_ids_are_deterministic():
    first = [c.chunk_id for c in chunk_document(make_doc(FAQ_DOC))]
    second = [c.chunk_id for c in chunk_document(make_doc(FAQ_DOC))]
    assert first == second


def test_chunk_ids_are_unique_even_when_a_question_repeats():
    body = (
        "# T\n\n## FAQ\n\n### Same question?\nFirst answer.\n\n### Same question?\nSecond answer."
    )
    ids = [c.chunk_id for c in chunk_document(make_doc(body))]
    assert len(ids) == 2 and len(set(ids)) == 2


def test_chunk_documents_preserves_document_order():
    docs = [make_doc(FAQ_DOC, doc_id="A-01"), make_doc(FAQ_DOC, doc_id="B-02")]
    chunks = chunk_documents(docs)
    assert [c.doc_id for c in chunks] == ["A-01", "A-01", "B-02", "B-02"]
    assert len({c.chunk_id for c in chunks}) == 4  # same text in two documents, still unique ids
