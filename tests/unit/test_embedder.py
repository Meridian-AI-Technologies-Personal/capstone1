"""Embedder tests: batching, ordering, caching, retries and clear errors. No network."""

import openai
import pytest
from tenacity import wait_none

from app.rag.embedder import EmbeddingCache, EmbeddingError, OpenAIEmbedder, cache_key
from smartdesk_fakes import FakeOpenAIClient, api_error


def make(client, cache=None, batch_size=100, max_attempts=5, api_key="test-key"):
    return OpenAIEmbedder(
        api_key=api_key,
        model="text-embedding-3-small",
        batch_size=batch_size,
        cache=cache,
        client=client,
        max_attempts=max_attempts,
        wait=wait_none(),  # never sleep in tests
    )


@pytest.fixture
def cache(tmp_path):
    store = EmbeddingCache(tmp_path / "cache")
    yield store
    store.close()


def test_texts_are_sent_in_batches():
    client = FakeOpenAIClient()
    make(client, batch_size=100).embed_documents([f"text {i}" for i in range(250)])
    assert [len(call) for call in client.calls] == [100, 100, 50]


def test_vectors_come_back_in_input_order_even_if_the_api_shuffles_them():
    client = FakeOpenAIClient()  # replies in reverse order
    texts = ["alpha", "beta", "gamma"]
    vectors = make(client).embed_documents(texts)
    assert vectors == [client.vector_for(t) for t in texts]


def test_identical_texts_are_embedded_once():
    client = FakeOpenAIClient()
    vectors = make(client).embed_documents(["same", "other", "same"])
    assert client.calls == [["same", "other"]]
    assert vectors[0] == vectors[2]


def test_second_call_is_served_from_the_cache(cache):
    client = FakeOpenAIClient()
    embedder = make(client, cache=cache)
    first = embedder.embed_documents(["one", "two"])
    second = embedder.embed_documents(["one", "two"])
    assert second == first
    assert len(client.calls) == 1
    assert embedder.stats.cache_hits == 2


def test_cache_survives_a_new_embedder_and_needs_no_key(tmp_path):
    first_cache = EmbeddingCache(tmp_path / "c")
    expected = make(FakeOpenAIClient(), cache=first_cache).embed_documents(["persist me"])
    first_cache.close()

    reopened = EmbeddingCache(tmp_path / "c")
    try:
        offline = OpenAIEmbedder(
            api_key="", cache=reopened, client=None, model="text-embedding-3-small"
        )
        assert offline.embed_documents(["persist me"]) == expected  # no key, no network
    finally:
        reopened.close()


def test_a_cache_miss_without_a_key_explains_what_to_do():
    embedder = OpenAIEmbedder(api_key="", client=None)
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        embedder.embed_documents(["needs the api"])


def test_cache_key_depends_on_the_model():
    assert cache_key("model-a", "text") != cache_key("model-b", "text")
    assert cache_key("model-a", "text") == cache_key("model-a", "text")


def test_rate_limit_is_retried_until_it_works():
    client = FakeOpenAIClient(
        script=[api_error(openai.RateLimitError), api_error(openai.RateLimitError), None]
    )
    vectors = make(client).embed_documents(["hello"])
    assert len(client.calls) == 3
    assert vectors == [client.vector_for("hello")]


def test_server_errors_and_dropped_connections_are_retried():
    import httpx

    dropped = api_error(openai.APIConnectionError)
    client = FakeOpenAIClient(script=[api_error(openai.InternalServerError, 500), dropped, None])
    make(client).embed_documents(["hello"])
    assert len(client.calls) == 3
    assert isinstance(dropped.request, httpx.Request)


def test_gives_up_after_max_attempts_with_a_clear_error():
    errors = [api_error(openai.RateLimitError) for _ in range(10)]
    client = FakeOpenAIClient(script=errors)
    with pytest.raises(EmbeddingError, match="after 3 attempts"):
        make(client, max_attempts=3).embed_documents(["hello"])
    assert len(client.calls) == 3


def test_a_bad_key_is_not_retried():
    client = FakeOpenAIClient(script=[api_error(openai.AuthenticationError, 401)])
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        make(client).embed_documents(["hello"])
    assert len(client.calls) == 1  # retrying a wrong key can never help


def test_empty_text_is_rejected_before_any_request():
    client = FakeOpenAIClient()
    for bad in ("", "   ", "\n"):
        with pytest.raises(ValueError):
            make(client).embed_documents(["fine", bad])
    assert client.calls == []


def test_embed_query_returns_a_single_vector():
    client = FakeOpenAIClient()
    assert make(client).embed_query("question") == client.vector_for("question")


def test_a_short_reply_is_an_error():
    class ShortClient(FakeOpenAIClient):
        def _create(self, model, input):  # noqa: A002
            response = super()._create(model, input)
            response.data = response.data[:-1]
            return response

    with pytest.raises(EmbeddingError, match="got"):
        make(ShortClient()).embed_documents(["a", "b"])
