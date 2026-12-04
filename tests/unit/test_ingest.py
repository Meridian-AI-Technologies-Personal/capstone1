"""M1 tests: parsing knowledge-base files into Document objects."""

from pathlib import Path

import pytest

from app.rag.ingest import load_documents, parse_document

VALID = """---
id: T-01
title: Test Policy
domain: IT
topic: testing
owner: Tester
last_updated: 2026-10-01
source: "synthetic (LLM-authored)"
---

# Test Policy

Body text here.
"""


def write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")  # newline="" keeps CRLF as written
    return path


def test_parse_valid_document(tmp_path):
    doc = parse_document(write(tmp_path, "ok.md", VALID))
    assert doc.doc_id == "T-01"
    assert doc.title == "Test Policy"
    assert doc.domain == "IT"
    assert doc.topic == "testing"
    assert doc.source == "synthetic (LLM-authored)"
    assert doc.body.startswith("# Test Policy")
    assert doc.body.endswith("Body text here.")  # trailing whitespace stripped


def test_parse_handles_windows_line_endings(tmp_path):
    doc = parse_document(write(tmp_path, "crlf.md", VALID.replace("\n", "\r\n")))
    assert doc.doc_id == "T-01"
    assert "\r" not in doc.body


def test_parse_source_containing_colons_is_a_single_string(tmp_path):
    text = VALID.replace(
        'source: "synthetic (LLM-authored)"',
        'source: "hf:strova-ai/hr-policies-qa-dataset (adapted: rules)"',
    )
    doc = parse_document(write(tmp_path, "colon.md", text))
    assert doc.source == "hf:strova-ai/hr-policies-qa-dataset (adapted: rules)"


def test_parse_missing_key_names_the_file_and_the_key(tmp_path):
    bad = write(tmp_path, "bad.md", VALID.replace("topic: testing\n", ""))
    with pytest.raises(ValueError) as error:
        parse_document(bad)
    assert "bad.md" in str(error.value)
    assert "topic" in str(error.value)


def test_parse_without_front_matter_raises(tmp_path):
    bad = write(tmp_path, "plain.md", "# Just a heading\n\nNo front matter.\n")
    with pytest.raises(ValueError) as error:
        parse_document(bad)
    assert "plain.md" in str(error.value)


def test_load_documents_is_sorted_and_ignores_non_markdown(tmp_path):
    write(tmp_path, "it/IT-01.md", VALID.replace("T-01", "IT-01"))
    write(tmp_path, "hr/HR-02.md", VALID.replace("T-01", "HR-02"))
    write(tmp_path, "hr/.gitkeep", "")
    write(tmp_path, "notes.txt", "not a document")
    docs = load_documents(tmp_path)
    assert [d.doc_id for d in docs] == ["HR-02", "IT-01"]  # sorted by path: hr/ before it/


def test_load_documents_rejects_duplicate_ids(tmp_path):
    write(tmp_path, "a.md", VALID)
    write(tmp_path, "b.md", VALID)
    with pytest.raises(ValueError, match="duplicate"):
        load_documents(tmp_path)


@pytest.mark.integration
def test_real_knowledge_base_loads():
    docs = load_documents()
    assert len(docs) == 35
    by_domain: dict[str, int] = {}
    for doc in docs:
        by_domain[doc.domain] = by_domain.get(doc.domain, 0) + 1
    assert by_domain == {"IT": 12, "HR": 13, "Onboarding": 5, "Payroll": 5}
    assert len({d.doc_id for d in docs}) == 35
    assert all(d.body.startswith("# ") for d in docs)
