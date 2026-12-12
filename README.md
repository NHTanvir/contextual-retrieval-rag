# contextual-retrieval-rag — Contextual Retrieval RAG in Python (Claude + BM25 + vector hybrid search)

[![CI](https://github.com/NHTanvir/contextual-retrieval-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/contextual-retrieval-rag/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**contextual-retrieval-rag** is a small Python library and CLI for retrieval-augmented generation (RAG) that implements Anthropic's **Contextual Retrieval**: Claude writes a short, document-aware context for every chunk before it is indexed, then **BM25 + vector hybrid search** fused with **Reciprocal Rank Fusion (RRF)** finds the right chunks and Claude answers with inline citations. No vector database, no framework — just NumPy and the Anthropic SDK.

## What is Contextual Retrieval?

Standard RAG splits documents into chunks, and chunks lose their context ("the company's revenue grew 3%" — which company? which quarter?). Contextual Retrieval prepends a 1–2 sentence explanation of where each chunk sits in its document, and indexes that text with both embeddings and BM25. In [Anthropic's published evaluation](https://www.anthropic.com/news/contextual-retrieval), contextual embeddings plus contextual BM25 cut the top-20 retrieval failure rate by 49%, and by 67% when combined with reranking.

## How does it work?

1. **Chunk** each document on word boundaries with overlap.
2. **Contextualize**: Claude reads the whole document (sent once as a prompt-cached prefix) and writes context for each chunk.
3. **Index** `context + chunk` in a BM25 inverted index and a dense vector matrix.
4. **Search** both retrievers and fuse their rankings with Reciprocal Rank Fusion.
5. **Answer**: Claude answers from the top chunks and cites them like `[1]`.

```mermaid
flowchart LR
    D[Documents] --> C[Chunk]
    C --> X[Claude writes chunk context<br/>prompt-cached document]
    X --> B[BM25 index]
    X --> V[Vector index]
    Q[Question] --> B & V
    B --> F[Reciprocal Rank Fusion]
    V --> F
    F --> A[Claude answer with citations]
```

## Quickstart

```bash
pip install git+https://github.com/NHTanvir/contextual-retrieval-rag
export ANTHROPIC_API_KEY=sk-ant-...

contextual-rag index ./docs                 # chunk + Claude context + hybrid index
contextual-rag search "error code E1234"    # inspect fused BM25/vector ranks
contextual-rag ask "How do I reset my password?"
```

```python
from contextual_rag import ContextualRAG

rag = ContextualRAG()                       # Claude (claude-opus-5-5) via ANTHROPIC_API_KEY
rag.add_document("handbook.md", open("handbook.md").read())
answer = rag.ask("What is the refund window?")
print(answer.text)                          # "Refunds are accepted within 30 days [1]."
for hit in answer.sources:
    print(hit.chunk.id, hit.bm25_rank, hit.dense_rank)
```

Run `contextual-rag index ./docs --no-context` to get plain hybrid search with no API calls.

## Hybrid search vs. single retrievers

| Retriever | Exact terms (IDs, error codes, names) | Paraphrases / meaning | API calls at index time |
|---|---|---|---|
| BM25 only | strong | weak | none |
| Vectors only | weak | strong | none (local embedder) |
| Hybrid (BM25 + vectors + RRF) | strong | strong | none |
| **Contextual hybrid (this repo)** | strong, with document context | strong, with document context | one cheap Claude call per chunk |

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `ContextualRAG(contextual=...)` | `True` | generate chunk context with Claude |
| `chunk_size` / `overlap` | `800` / `100` | characters per chunk / shared between chunks |
| `rrf_k` | `60` | RRF constant (higher = flatter fusion) |
| `embedder` | `HashingEmbedder()` | any object with `name` and `embed(texts) -> ndarray` |
| `CONTEXTUAL_RAG_MODEL` env / `--model` | `claude-opus-5-5` | Claude model for context and answers |

Context generation uses `effort="low"`, answers use `effort="medium"`, and on supported models requests opt into Anthropic's server-side refusal fallback.

## FAQ

**What is hybrid search in RAG?** Running keyword search (BM25) and semantic vector search on the same query and merging the results, so exact matches and paraphrases are both retrieved.

**What is Reciprocal Rank Fusion?** A rank-merging formula, `score = Σ 1 / (k + rank)`, from [Cormack et al. (2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf). It needs no score normalization, which is why it is the default way to combine BM25 and vector results.

**Does contextual retrieval get expensive?** Each document is sent once as a cached prefix and reused for all of its chunks, so you mostly pay for short context outputs. Use `--no-context` to skip it.

**Do I need a vector database?** No. Vectors live in a NumPy matrix saved next to the BM25 data; that is plenty for tens of thousands of chunks.

**Which embedding model does it use?** A dependency-free hashing embedder by default. Pass any embedder with an `embed()` method for real semantic embeddings.

## Neural embeddings with fastembed

For semantic recall, install the optional extra and pick a local ONNX model (no GPU or API key needed):

```bash
pip install "contextual-retrieval-rag[fastembed] @ git+https://github.com/NHTanvir/contextual-retrieval-rag"
contextual-rag index ./docs --embedder fastembed:BAAI/bge-small-en-v1.5
```

The embedder name is stored with the index, so `search` and `ask` reload the same model automatically.

## Limitations

- The default hashing embedder matches words and bigrams, not meaning; plug in a neural embedder for semantic recall.
- Exact (brute-force) vector search; for millions of chunks use an ANN index.
- English stopword list in the BM25 tokenizer.

## Contributing

Issues and pull requests are welcome. Run `pip install -e ".[dev]" && pytest` before opening a PR.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If this project helps your work, use GitHub's "Cite this repository" button (see [CITATION.cff](CITATION.cff)).
