import sys
from types import SimpleNamespace

import pytest

from npcpy.gen import embeddings as embeddings_mod


@pytest.fixture
def fake_openai(monkeypatch):
    """Fake OpenAI client that enforces the per-request input-count limit."""
    calls = []

    class FakeEmbeddings:
        def create(self, input, model):
            calls.append(list(input))
            if len(input) > 2048:
                raise ValueError("'$.input' is invalid: at most 2048 inputs")
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[float(t)]) for t in input]
            )

    class FakeOpenAI:
        def __init__(self, *a, **kw):
            self.embeddings = FakeEmbeddings()

    monkeypatch.setattr(embeddings_mod, "OpenAI", FakeOpenAI, raising=False)
    return calls


def test_more_than_2048_inputs_are_split_and_order_kept(fake_openai):
    texts = [str(i) for i in range(5000)]
    out = embeddings_mod.get_openai_embeddings(texts)
    assert out == [[float(i)] for i in range(5000)]
    assert all(len(c) <= 2048 for c in fake_openai)
    assert len(fake_openai) == 3


def test_large_chunks_are_split_by_size(fake_openai):
    # 100 chunks of 8000 chars (the RAG chunk size) is well over the
    # per-request token budget even though it is under 2048 inputs.
    texts = ["1" * 8000] * 100
    out = embeddings_mod.get_openai_embeddings(texts)
    assert len(out) == 100
    assert len(fake_openai) > 1
    assert all(
        sum(len(t) for t in c) <= embeddings_mod.OPENAI_EMBED_MAX_CHARS
        for c in fake_openai
    )


def test_small_input_is_one_request(fake_openai):
    assert embeddings_mod.get_openai_embeddings(["1", "2"]) == [[1.0], [2.0]]
    assert len(fake_openai) == 1
