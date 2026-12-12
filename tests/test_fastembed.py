import sys
import types

import numpy as np

from contextual_rag.retrieval import FastEmbedEmbedder, get_embedder


class FakeTextEmbedding:
    def __init__(self, model_name):
        self.model_name = model_name

    def embed(self, texts):
        for text in texts:
            yield np.array([len(text), 1.0, 0.0])


def test_fastembed_spec_builds_normalised_vectors(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTextEmbedding))
    embedder = get_embedder("fastembed:BAAI/bge-small-en-v1.5")
    assert isinstance(embedder, FastEmbedEmbedder)
    assert embedder.name == "fastembed:BAAI/bge-small-en-v1.5"
    vectors = embedder.embed(["a", "abcd"])
    assert vectors.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
