"""ChromaStore tests with a fake embedder and a throwaway database folder. No network."""

import pytest

from app.rag.models import Chunk
from app.rag.vector_store import ChromaStore, IndexMismatchError, IndexNotBuiltError
from smartdesk_fakes import HashingEmbedder

EMBEDDER = HashingEmbedder()


def make_chunk(number: int, text: str, domain: str = "IT") -> Chunk:
    return Chunk(
        chunk_id=f"id-{number}",
        doc_id=f"{domain[:2].upper()}-{number:02d}",
        title="Some Policy",
        domain=domain,
        topic="testing",
        kind="faq",
        section_path="FAQ > Question?",
        text_display=text,
        text_embed=f"Some Policy > FAQ\n\n{text}",
        token_count=12,
        origin="synthetic (LLM-authored)",
    )


CHUNKS = [
    make_chunk(1, "Reset your password on the self service portal", "IT"),
    make_chunk(2, "Connect to the vpn using the Meridian Connect client", "IT"),
    make_chunk(3, "Casual leave is twelve days a year", "HR"),
    make_chunk(4, "Payday is the last working day of the month", "Payroll"),
]


def build(path, chunks=CHUNKS, model="fake-hash-256", batch_size=None):
    store = ChromaStore(path, collection="test_kb", embedding_model=model, batch_size=batch_size)
    store.rebuild(chunks, EMBEDDER.embed_documents([c.text_embed for c in chunks]))
    return store


def test_query_returns_the_closest_chunk_first(tmp_path):
    store = build(tmp_path)
    hits = store.query(EMBEDDER.embed_query("reset password portal"), k=3)
    assert hits[0][0].chunk_id == "id-1"
    similarities = [similarity for _, similarity in hits]
    assert similarities == sorted(similarities, reverse=True)


def test_an_identical_text_has_similarity_one(tmp_path):
    store = build(tmp_path)
    chunk, similarity = store.query(EMBEDDER.embed_query(CHUNKS[1].text_embed), k=1)[0]
    assert chunk.chunk_id == "id-2"
    assert similarity == pytest.approx(1.0, abs=1e-3)  # proves cosine distance, not L2


def test_a_chunk_survives_storage_unchanged(tmp_path):
    store = build(tmp_path)
    original = CHUNKS[2]
    returned = store.query(EMBEDDER.embed_query(original.text_embed), k=1)[0][0]
    assert returned == original  # every field round-trips through Chroma


def test_domain_filter_only_returns_that_domain(tmp_path):
    store = build(tmp_path)
    vector = EMBEDDER.embed_query("leave days year")
    assert {c.domain for c, _ in store.query(vector, k=4, domain="IT")} == {"IT"}
    assert (
        store.query(vector, k=4, domain="Onboarding") == []
    )  # no such domain: empty, not an error


def test_k_larger_than_the_collection_is_fine(tmp_path):
    store = build(tmp_path)
    assert len(store.query(EMBEDDER.embed_query("anything"), k=50)) == 4


def test_the_index_persists_to_disk(tmp_path):
    build(tmp_path)
    reopened = ChromaStore(tmp_path, collection="test_kb", embedding_model="fake-hash-256")
    assert reopened.count() == 4


def test_rebuild_replaces_instead_of_accumulating(tmp_path):
    build(tmp_path)
    store = build(tmp_path, chunks=CHUNKS[:2])
    assert store.count() == 2
    ids = {c.chunk_id for c, _ in store.query(EMBEDDER.embed_query("leave"), k=10)}
    assert ids == {"id-1", "id-2"}  # removed chunks can no longer be retrieved


def test_large_builds_are_split_into_batches(tmp_path):
    many = [make_chunk(i, f"distinct text number {i} about topic{i}") for i in range(7)]
    assert build(tmp_path, chunks=many, batch_size=3).count() == 7


def test_opening_before_building_says_how_to_build(tmp_path):
    store = ChromaStore(tmp_path, collection="test_kb")
    with pytest.raises(IndexNotBuiltError, match="build_kb"):
        store.query([0.1] * 256)


def test_a_different_embedding_model_is_refused(tmp_path):
    build(tmp_path, model="fake-hash-256")
    other = ChromaStore(tmp_path, collection="test_kb", embedding_model="some-other-model")
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        other.query(EMBEDDER.embed_query("anything"))


def test_a_query_vector_of_the_wrong_size_is_refused(tmp_path):
    store = build(tmp_path)
    with pytest.raises(IndexMismatchError, match="dimensions"):
        store.query([0.1, 0.2, 0.3])


def test_rebuild_validates_its_input(tmp_path):
    store = ChromaStore(tmp_path, collection="test_kb")
    with pytest.raises(ValueError):
        store.rebuild(CHUNKS, [[0.1] * 4])  # 4 chunks, 1 vector
    with pytest.raises(ValueError):
        store.rebuild([], [])
