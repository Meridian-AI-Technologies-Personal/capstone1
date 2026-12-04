"""Regression tests for the M4 fixes: argument checks, corrupt files, tokenizer fingerprint."""

import json

import pytest

from app.rag.bm25 import BM25Index, STOPWORDS, tokenizer_fingerprint
from app.rag.checks import check_domain, check_k
from app.rag.models import DOMAINS
from app.rag.retriever import DenseRetriever
from app.rag.vector_store import ChromaStore, IndexMismatchError
from smartdesk_fakes import HashingEmbedder
from test_bm25 import CORPUS


# --- check_k / check_domain -----------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, -100, 1.5, "3", None, True])
def test_check_k_rejects_non_positive_and_non_integers(bad):
    with pytest.raises(ValueError, match="positive integer"):
        check_k(bad)


def test_check_k_accepts_positive_integers():
    assert check_k(1) == 1 and check_k(50) == 50


def test_check_domain_accepts_the_four_domains_and_none():
    assert check_domain(None) is None
    assert all(check_domain(d) == d for d in DOMAINS)


@pytest.mark.parametrize("bad", ["it", "hr", "Finance", "", " IT"])
def test_check_domain_rejects_anything_else(bad):
    with pytest.raises(ValueError, match="unknown domain"):
        check_domain(bad)


# --- the original bug: k=-1 used to return "everything but the last" --------------------------


def test_bm25_rejects_a_negative_k_instead_of_returning_almost_everything():
    index = BM25Index(CORPUS)
    with pytest.raises(ValueError):
        index.search("day", k=-1)
    with pytest.raises(ValueError):
        index.search("day", k=0)


def test_bm25_rejects_a_mistyped_domain_instead_of_returning_nothing():
    with pytest.raises(ValueError, match="unknown domain"):
        BM25Index(CORPUS).search("day", domain="it")


def test_dense_search_validates_before_spending_an_embedding_call(tmp_path):
    embedder = HashingEmbedder()
    store = ChromaStore(tmp_path, collection="checks_kb", embedding_model=embedder.model_name)
    retriever = DenseRetriever(store, embedder)
    with pytest.raises(ValueError):
        retriever.search("how do I reset my password", k=0)
    with pytest.raises(ValueError):
        retriever.search("how do I reset my password", domain="it")
    assert embedder.calls == 0  # no embedding request was made for the bad calls


def test_chroma_store_validates_too(tmp_path):
    store = ChromaStore(tmp_path, collection="checks_kb")
    with pytest.raises(ValueError):
        store.query([0.1] * 4, k=-3)


# --- unreadable or outdated index files give a clear rebuild message --------------------------


@pytest.mark.parametrize("content", ["{not json", "", "[]", '{"chunks": "nope"}', "null"])
def test_a_corrupt_bm25_file_says_to_rebuild(tmp_path, content):
    path = tmp_path / "bm25.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        BM25Index.load(path)


def test_a_file_with_unexpected_chunk_fields_says_to_rebuild(tmp_path):
    path = tmp_path / "bm25.json"
    BM25Index(CORPUS).save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["chunks"][0]["surprise_field"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        BM25Index.load(path)


# --- tokenizer fingerprint ------------------------------------------------------------------


def test_the_fingerprint_changes_when_the_stopword_list_changes():
    base = tokenizer_fingerprint(STOPWORDS)
    assert tokenizer_fingerprint(STOPWORDS) == base  # stable
    assert tokenizer_fingerprint(STOPWORDS | {"newword"}) != base
    assert tokenizer_fingerprint(STOPWORDS - {"the"}) != base


def test_an_index_built_with_a_different_stopword_list_is_refused(tmp_path):
    path = tmp_path / "bm25.json"
    BM25Index(CORPUS).save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tokenizer_version"] = tokenizer_fingerprint(STOPWORDS | {"extra"})
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        BM25Index.load(path)


# --- id accessors used by the consistency check -----------------------------------------------


def test_bm25_and_chroma_expose_their_chunk_ids(tmp_path):
    from test_vector_store import CHUNKS, EMBEDDER

    store = ChromaStore(tmp_path, collection="ids_kb", embedding_model=EMBEDDER.model_name)
    store.rebuild(CHUNKS, EMBEDDER.embed_documents([c.text_embed for c in CHUNKS]))
    assert store.ids() == frozenset(c.chunk_id for c in CHUNKS)
    assert BM25Index(CHUNKS).chunk_ids == frozenset(c.chunk_id for c in CHUNKS)
