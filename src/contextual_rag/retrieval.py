"""Sparse (BM25) and dense retrieval plus Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how in is it its of on or that the "
    "this to was were what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens without English stopwords."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over an inverted index; document ids are insertion positions."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []

    def add(self, texts: Sequence[str]) -> None:
        for text in texts:
            counts = Counter(tokenize(text))
            for term, tf in counts.items():
                self.postings[term].append((len(self.lengths), tf))
            self.lengths.append(sum(counts.values()))

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top ``k`` (id, score) pairs for ``query``."""
        n = len(self.lengths)
        if not n:
            return []
        avgdl = sum(self.lengths) / n or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[doc] / avgdl)
                scores[doc] += idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]


class HashingEmbedder:
    """Dependency-free embedder: signed feature hashing of words and bigrams."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing:{dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            for feature in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                out[row, h % self.dim] += 1.0 if h >> 63 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


class FastEmbedEmbedder:
    """Local ONNX sentence embeddings via fastembed (``pip install "contextual-retrieval-rag[fastembed]"``)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError('install the extra: pip install "contextual-retrieval-rag[fastembed]"') from exc
        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)


def get_embedder(spec: str = "hashing"):
    """Build an embedder from ``hashing[:dim]`` or ``fastembed[:model]``."""
    kind, _, arg = spec.partition(":")
    if kind == "hashing":
        return HashingEmbedder(int(arg or 1024))
    if kind == "fastembed":
        return FastEmbedEmbedder(arg) if arg else FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {spec!r}")


def dense_search(matrix: np.ndarray, query: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
    """Exact cosine top-k over L2-normalised rows."""
    if matrix.size == 0:
        return []
    sims = matrix @ query
    return [(int(i), float(sims[i])) for i in np.argsort(-sims)[:k]]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[Hashable, float]]:
    """Fuse ranked lists with score(d) = sum(w / (k + rank)), best first."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[Hashable, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
