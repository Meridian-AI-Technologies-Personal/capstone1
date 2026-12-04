"""BM25 tests on tiny hand-made corpora. No network, no real KB."""

import json

import pytest

from app.rag.bm25 import TOKENIZER_VERSION, BM25Index, tokenize
from app.rag.models import Chunk
from app.rag.vector_store import IndexMismatchError, IndexNotBuiltError


def make_chunk(number: int, text: str, domain: str = "IT") -> Chunk:
    return Chunk(
        chunk_id=f"id-{number}",
        doc_id=f"{domain[:2].upper()}-{number:02d}",
        title="Policy",
        domain=domain,
        topic="testing",
        kind="faq",
        section_path="FAQ > Question?",
        text_display=text,
        text_embed=f"Policy > FAQ\n\n{text}",
        token_count=10,
        origin="synthetic (LLM-authored)",
    )


CORPUS = [
    make_chunk(1, "Reset your password on the self service portal", "IT"),
    make_chunk(2, "Switch to TCP fallback if the router blocks UDP port 51820", "IT"),
    make_chunk(3, "Receipts are mandatory for any expense above Rs 500", "HR"),
    make_chunk(4, "Casual leave is twelve days a year", "HR"),
    make_chunk(5, "Payday is the last working day of every month", "Payroll"),
]


# --- tokenizer ------------------------------------------------------------------------------


def test_tokenizer_lowercases_and_splits_on_punctuation():
    assert tokenize("Rs 500!") == ["rs", "500"]
    assert tokenize("Self-Service Portal.") == ["self", "service", "portal"]


def test_tokenizer_keeps_numbers_and_short_terms():
    tokens = tokenize("UDP port 51820, IC, VPN, ext 2020")
    assert {"51820", "ic", "vpn", "ext", "2020", "udp"} <= set(tokens)


def test_tokenizer_drops_stopwords():
    assert tokenize("How do I reset my password") == ["reset", "password"]


def test_tokenizer_folds_simple_plurals_but_not_words_ending_in_ss():
    assert tokenize("licences") == tokenize("licence")
    assert tokenize("passwords") == ["password"]
    assert tokenize("access") == ["access"]


def test_tokenizer_returns_nothing_for_empty_or_symbol_only_text():
    assert tokenize("") == []
    assert tokenize("?!  ...") == []
    assert tokenize("how do i") == []  # only stopwords


# --- searching ------------------------------------------------------------------------------


def test_an_exact_number_finds_its_chunk_first():
    results = BM25Index(CORPUS).search("UDP port 51820")
    assert results[0][0].chunk_id == "id-2"


def test_a_rare_word_outweighs_common_words():
    # "month" appears once; "day" appears in two chunks. The rarer word should decide.
    results = BM25Index(CORPUS).search("working day month")
    assert results[0][0].chunk_id == "id-5"


def test_plural_and_singular_queries_match():
    assert BM25Index(CORPUS).search("receipt")[0][0].chunk_id == "id-3"  # text says "Receipts"


def test_scores_are_sorted_highest_first_and_positive():
    scores = [score for _, score in BM25Index(CORPUS).search("day leave expense", k=10)]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_no_shared_word_means_no_results():
    assert BM25Index(CORPUS).search("flickering monitor") == []
    assert BM25Index(CORPUS).search("how do i") == []  # stopwords only


def test_k_limits_the_number_of_results():
    assert len(BM25Index(CORPUS).search("day", k=1)) == 1


def test_domain_filter_only_returns_that_domain():
    results = BM25Index(CORPUS).search("day", k=10, domain="HR")
    assert results and {chunk.domain for chunk, _ in results} == {"HR"}
    assert BM25Index(CORPUS).search("day", k=10, domain="Onboarding") == []


def test_ties_keep_the_original_order():
    # The word must be RARE in the corpus. BM25 gives a word found in most chunks no weight at all,
    # so two identical chunks alone (100% of the corpus) would not match anything.
    twins = [
        make_chunk(1, "identical sentence about widgets"),
        make_chunk(2, "identical sentence about widgets"),
        make_chunk(3, "completely different topic one"),
        make_chunk(4, "completely different topic two"),
        make_chunk(5, "completely different topic three"),
    ]
    ids = [chunk.chunk_id for chunk, _ in BM25Index(twins).search("widgets")]
    assert ids == ["id-1", "id-2"]


def test_a_word_found_in_most_chunks_carries_no_weight():
    everywhere = [make_chunk(i, "the common word appears here") for i in range(1, 5)]
    assert BM25Index(everywhere).search("common") == []


def test_an_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        BM25Index([])


# --- saving and loading ---------------------------------------------------------------------


def test_save_and_load_give_identical_results(tmp_path):
    path = tmp_path / "idx" / "bm25.json"
    original = BM25Index(CORPUS)
    original.save(path)
    reloaded = BM25Index.load(path)
    assert reloaded.search("UDP port 51820") == original.search("UDP port 51820")
    assert reloaded.search("receipt expense") == original.search("receipt expense")
    assert len(reloaded) == len(CORPUS)


def test_a_saved_chunk_comes_back_unchanged(tmp_path):
    path = tmp_path / "bm25.json"
    BM25Index(CORPUS).save(path)
    chunk, _ = BM25Index.load(path).search("payday")[0]
    assert chunk == CORPUS[4]


def test_loading_a_missing_index_says_how_to_build_it(tmp_path):
    with pytest.raises(IndexNotBuiltError, match="build_kb"):
        BM25Index.load(tmp_path / "nope.json")


def test_an_index_from_another_tokenizer_version_is_refused(tmp_path):
    path = tmp_path / "old.json"
    BM25Index(CORPUS).save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tokenizer_version"] = "0-ancient"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert TOKENIZER_VERSION != "0-ancient"
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        BM25Index.load(path)


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    BM25Index(CORPUS).save(tmp_path / "bm25.json")
    assert [p.name for p in tmp_path.iterdir()] == ["bm25.json"]
