"""Evaluation maths and labelling, on tiny hand-made cases. No network, no models."""

import json
from pathlib import Path

import pytest

from app.rag.evaluation import (
    CaseResult,
    EvalCase,
    EvalRun,
    evaluate,
    first_relevant_rank,
    label_cases,
    load_cases,
    paired_bootstrap,
    relevant_chunk_ids,
    render_markdown,
    summarize,
    summarize_by,
)
from app.rag.models import Chunk, RetrievedChunk


def chunk(chunk_id: str, doc: str, text: str) -> Chunk:
    return Chunk(
        chunk_id,
        doc,
        "Title",
        "IT",
        "t",
        "policy",
        "Heading",
        text,
        f"Title > Heading\n\n{text}",
        5,
        "synthetic",
    )


def case(
    case_id="C1",
    query="q",
    style="paraphrase",
    docs=("IT-01",),
    contains=("180 days",),
    author="claude",
) -> EvalCase:
    return EvalCase(case_id, query, style, tuple(docs), tuple(contains), author)


def write(tmp_path, *rows) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


ROW = {
    "id": "R1",
    "query": "how long",
    "style": "paraphrase",
    "doc": "IT-01",
    "contains": "180 days",
}


# ---------------------------------------------------------------------------------- loading


def test_loading_accepts_a_string_or_a_list_for_doc_and_contains(tmp_path):
    path = write(
        tmp_path,
        ROW,
        {**ROW, "id": "R2", "query": "other", "doc": ["IT-01", "IT-02"], "contains": ["a", "b"]},
    )
    one, two = load_cases(path)
    assert one.doc_ids == ("IT-01",) and one.contains == ("180 days",)
    assert two.doc_ids == ("IT-01", "IT-02") and two.contains == ("a", "b")
    assert one.author == "claude"


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"style": "weird"}, "style"),
        ({"contains": ""}, "missing contains"),
        ({"contains": []}, "missing contains"),
        ({"doc": "  "}, "missing doc"),
        ({"query": ""}, "missing query"),
    ],
)
def test_loading_rejects_malformed_rows_with_the_line_number(tmp_path, bad, message):
    with pytest.raises(ValueError, match=f"line 1.*{message}"):
        load_cases(write(tmp_path, {**ROW, **bad}))


def test_loading_rejects_duplicate_ids_and_duplicate_questions(tmp_path):
    with pytest.raises(ValueError, match="duplicate id"):
        load_cases(write(tmp_path, ROW, {**ROW, "query": "different"}))
    with pytest.raises(ValueError, match="duplicate query"):
        load_cases(write(tmp_path, ROW, {**ROW, "id": "R2", "query": "  HOW   long "}))


def test_loading_rejects_bad_json_missing_files_and_empty_files(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_cases(bad)
    with pytest.raises(ValueError, match="not found"):
        load_cases(tmp_path / "nope.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no cases"):
        load_cases(empty)


# ----------------------------------------------------------------------------------- labels


def test_a_chunk_is_relevant_only_in_the_named_document_and_with_the_fact():
    chunks = [
        chunk("a", "IT-01", "Passwords expire every **180 days**."),
        chunk("b", "IT-01", "Nothing about it."),
        chunk("c", "IT-02", "Also 180 days here, but another document."),
    ]
    assert relevant_chunk_ids(case(), chunks) == {"a"}


def test_any_of_several_facts_and_documents_counts():
    chunks = [
        chunk("a", "IT-01", "first fact"),
        chunk("b", "IT-02", "second fact"),
        chunk("c", "IT-03", "first fact"),
    ]
    both = case(docs=("IT-01", "IT-02"), contains=("first fact", "second fact"))
    assert relevant_chunk_ids(both, chunks) == {"a", "b"}


def test_matching_ignores_case_markdown_and_line_breaks():
    chunks = [chunk("a", "IT-01", "Report within\n**24  Hours** of loss")]
    assert relevant_chunk_ids(case(contains=("within 24 hours",)), chunks) == {"a"}


def test_labelling_fails_loudly_when_a_case_matches_no_chunk():
    chunks = [chunk("a", "IT-01", "unrelated")]
    with pytest.raises(ValueError, match="C1.*IT-01"):
        label_cases([case()], chunks)


# ------------------------------------------------------------------------------------- ranks


def test_first_relevant_rank_is_one_based_and_none_when_absent():
    assert first_relevant_rank(["x", "a", "b"], frozenset({"a", "b"})) == 2
    assert first_relevant_rank(["x", "y"], frozenset({"a"})) is None
    assert first_relevant_rank([], frozenset({"a"})) is None


def test_evaluate_records_rank_and_asks_for_the_full_depth():
    asked = []

    def search(query, k):
        asked.append((query, k))
        return [
            RetrievedChunk(chunk("x", "IT-09", "n")),
            RetrievedChunk(chunk("a", "IT-01", "180 days")),
        ]

    results = evaluate(search, [case()], {"C1": frozenset({"a"})}, depth=10)
    assert asked == [("q", 10)]
    assert results[0].rank == 2 and results[0].reciprocal_rank == 0.5
    assert results[0].milliseconds >= 0
    assert results[0].top_chunks[0].startswith("IT-09")


def test_evaluate_rejects_a_depth_too_small_for_hit_at_5():
    with pytest.raises(ValueError, match="depth"):
        evaluate(lambda q, k: [], [case()], {"C1": frozenset({"a"})}, depth=3)


# -------------------------------------------------------------------------------- summaries


def result(case_id, rank, ms=1.0) -> CaseResult:
    return CaseResult(case_id, rank, (), ms)


def test_summary_computes_hit_at_k_and_mrr_by_hand():
    results = [result("1", 1), result("2", 2), result("3", 4), result("4", None)]
    s = summarize(results)
    assert s.cases == 4
    assert s.hits == {1: 0.25, 3: 0.5, 5: 0.75}
    assert s.mrr == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)


def test_summary_of_nothing_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        summarize([])


def test_summaries_can_be_grouped_by_style_or_author():
    cases = [
        case("1", "a", "typo"),
        case("2", "b", "typo"),
        case("3", "c", "exact", author="rahil"),
    ]
    results = [result("1", 1), result("2", None), result("3", 1)]
    by_style = summarize_by(results, cases, lambda c: c.style)
    assert by_style["typo"].cases == 2 and by_style["typo"].mrr == 0.5
    assert by_style["exact"].mrr == 1.0
    assert set(summarize_by(results, cases, lambda c: c.author)) == {"claude", "rahil"}


# --------------------------------------------------------------------------------- bootstrap


def test_identical_systems_are_not_different():
    a = [result(str(i), 1 + i % 3) for i in range(30)]
    c = paired_bootstrap(a, a)
    assert c.mean_difference == 0 and c.ties == 30 and not c.significant


def test_a_clear_improvement_is_significant_and_a_clear_loss_is_too():
    worse = [result(str(i), 3) for i in range(40)]
    better = [result(str(i), 1) for i in range(40)]
    up = paired_bootstrap(worse, better)
    assert up.significant and up.low > 0 and up.b_better == 40
    down = paired_bootstrap(better, worse)
    assert down.significant and down.high < 0 and down.a_better == 40


def test_a_small_noisy_difference_is_not_called_significant():
    a = [result(str(i), 1) for i in range(20)]
    b = [result(str(i), 2 if i == 0 else 1) for i in range(20)]  # one question got worse
    assert not paired_bootstrap(a, b).significant


def test_the_bootstrap_is_deterministic_for_a_seed():
    a = [result(str(i), 1 + i % 4) for i in range(25)]
    b = [result(str(i), 1 + (i + 1) % 4) for i in range(25)]
    assert paired_bootstrap(a, b, seed=3) == paired_bootstrap(a, b, seed=3)


def test_the_bootstrap_refuses_mismatched_results():
    with pytest.raises(ValueError):
        paired_bootstrap([result("1", 1)], [result("1", 1), result("2", 1)])
    with pytest.raises(ValueError, match="order"):
        paired_bootstrap([result("1", 1), result("2", 1)], [result("2", 1), result("1", 1)])


# ----------------------------------------------------------------------------------- report


def test_the_report_names_every_system_and_states_a_verdict():
    cases = [case(str(i), f"q{i}", "typo" if i % 2 else "exact") for i in range(12)]
    run = EvalRun(
        cases=cases,
        systems={
            "dense": [result(str(i), 3) for i in range(12)],
            "hybrid": [result(str(i), 1) for i in range(12)],
        },
    )
    text = render_markdown(run, baseline="dense")
    for needle in (
        "| dense |",
        "| hybrid |",
        "By query style",
        "better",
        "Questions the final system misses",
    ):
        assert needle in text
    assert "By author" not in text  # only one author, so no split


def test_the_report_splits_by_author_when_there_is_more_than_one():
    cases = [case("1", "a", author="claude"), case("2", "b", author="rahil")]
    run = EvalRun(
        cases=cases,
        systems={
            "dense": [result("1", 1), result("2", 1)],
            "hybrid": [result("1", 1), result("2", 2)],
        },
    )
    assert "By author" in render_markdown(run, baseline="dense")
