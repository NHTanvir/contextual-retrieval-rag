"""Contextual Retrieval pipeline: chunk, contextualize with Claude, hybrid search, cited answers."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .llm import LLM, ClaudeLLM
from .retrieval import BM25, HashingEmbedder, dense_search, get_embedder, reciprocal_rank_fusion

CONTEXT_PROMPT = """Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the \
purposes of improving search retrieval of the chunk. Answer only with the succinct context and \
nothing else."""

ANSWER_SYSTEM = (
    "Answer the question using only the numbered sources. Cite claims inline like [1] or [2][3]. "
    "If the sources do not contain the answer, say so instead of guessing."
)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    context: str = ""

    @property
    def indexed_text(self) -> str:
        """Context + chunk: what BM25 and the embedder actually see."""
        return f"{self.context}\n\n{self.text}" if self.context else self.text


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)


def split_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split on word boundaries into ~``size``-char chunks sharing ~``overlap`` chars."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    words, chunks, i = text.split(), [], 0
    while i < len(words):
        j, length = i, 0
        while j < len(words) and (j == i or length + 1 + len(words[j]) <= size):
            length += len(words[j]) + (j > i)
            j += 1
        chunks.append(" ".join(words[i:j]))
        if j == len(words):
            break
        k, back = j, 0
        while k > i + 1 and back + len(words[k - 1]) + 1 <= overlap:
            k -= 1
            back += len(words[k]) + 1
        i = k
    return chunks


class ContextualRAG:
    """Index documents with Contextual Retrieval, then search or ask with cited answers."""

    def __init__(
        self,
        llm: LLM | None = None,
        embedder=None,
        *,
        contextual: bool = True,
        chunk_size: int = 800,
        overlap: int = 100,
        rrf_k: int = 60,
        workers: int = 4,
    ) -> None:
        self._llm = llm
        self.embedder = embedder or HashingEmbedder()
        self.contextual = contextual
        self.chunk_size, self.overlap, self.rrf_k, self.workers = chunk_size, overlap, rrf_k, workers
        self.reranker = None
        self.query_transform = None
        self.chunks: list[Chunk] = []
        self.bm25 = BM25()
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = ClaudeLLM()
        return self._llm

    def situate(self, document: str, chunk: Chunk) -> str:
        """Claude-written context for one chunk; the document prefix is prompt-cached."""
        return self.llm.complete(
            "You write retrieval context for document chunks.",
            CONTEXT_PROMPT.format(chunk=chunk.text),
            cache_prefix=f"<document>\n{document}\n</document>",
            effort="low",
            max_tokens=4000,
        )

    def add_document(self, doc_id: str, text: str) -> int:
        """Chunk, contextualize and index one document; returns the number of chunks."""
        pieces = split_text(text, self.chunk_size, self.overlap)
        chunks = [Chunk(f"{doc_id}#{i}", doc_id, piece) for i, piece in enumerate(pieces)]
        if self.contextual and chunks:
            chunks[0].context = self.situate(text, chunks[0])  # first call writes the cache
            with ThreadPoolExecutor(self.workers) as pool:
                contexts = pool.map(lambda c: self.situate(text, c), chunks[1:])
                for chunk, context in zip(chunks[1:], contexts):
                    chunk.context = context
        if chunks:
            texts = [c.indexed_text for c in chunks]
            self.bm25.add(texts)
            vectors = self.embedder.embed(texts)
            self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])
            self.chunks.extend(chunks)
        return len(chunks)

    def search(self, query: str, k: int = 5, candidates: int = 30) -> list[Hit]:
        """Hybrid search: BM25 and dense rankings fused with Reciprocal Rank Fusion."""
        if not self.chunks:
            return []
        queries = self.query_transform(query) if self.query_transform else [query]
        rankings: list[list[int]] = []
        bm25_rank: dict[int, int] = {}
        dense_rank: dict[int, int] = {}
        for q, vector in zip(queries, self.embedder.embed(queries)):
            sparse = [i for i, _ in self.bm25.search(q, candidates)]
            dense = [i for i, _ in dense_search(self.matrix, vector, candidates)]
            rankings += [sparse, dense]
            for rank, i in enumerate(sparse, 1):
                bm25_rank[i] = min(rank, bm25_rank.get(i, rank))
            for rank, i in enumerate(dense, 1):
                dense_rank[i] = min(rank, dense_rank.get(i, rank))
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)[:candidates]
        hits = [Hit(self.chunks[i], s, bm25_rank.get(i), dense_rank.get(i)) for i, s in fused]
        if self.reranker:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]

    def ask(self, question: str, k: int = 5) -> Answer:
        """Retrieve ``k`` chunks and let Claude answer with inline citations."""
        hits = self.search(question, k)
        if not hits:
            return Answer("No documents indexed yet.")
        sources = "\n\n".join(
            f'<source id="{n}" doc="{h.chunk.doc_id}">\n{h.chunk.text}\n</source>'
            for n, h in enumerate(hits, 1)
        )
        prompt = f"{sources}\n\nQuestion: {question}"
        return Answer(self.llm.complete(ANSWER_SYSTEM, prompt, effort="medium"), hits)

    def save(self, path: str | Path) -> None:
        """Persist chunks (with contexts), vectors and settings to a directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        config = {
            "embedder": self.embedder.name,
            "contextual": self.contextual,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "rrf_k": self.rrf_k,
        }
        data = {"config": config, "chunks": [asdict(c) for c in self.chunks]}
        (path / "index.json").write_text(json.dumps(data))
        np.save(path / "vectors.npy", self.matrix)

    @classmethod
    def load(cls, path: str | Path, llm: LLM | None = None, embedder=None) -> ContextualRAG:
        """Load an index written by :meth:`save` (no re-embedding, no LLM calls)."""
        path = Path(path)
        data = json.loads((path / "index.json").read_text())
        config = data["config"]
        name = config.pop("embedder")
        rag = cls(llm, embedder or get_embedder(name), **config)
        rag.chunks = [Chunk(**c) for c in data["chunks"]]
        rag.bm25.add([c.indexed_text for c in rag.chunks])
        rag.matrix = np.load(path / "vectors.npy")
        return rag
