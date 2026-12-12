"""Contextual Retrieval RAG: Claude-contextualized chunks, BM25 + vector hybrid search, RRF."""

from .llm import LLM, ClaudeLLM
from .pipeline import Answer, Chunk, ContextualRAG, Hit, split_text
from .retrieval import BM25, HashingEmbedder, get_embedder, reciprocal_rank_fusion, tokenize

__version__ = "0.1.0"

__all__ = [
    "BM25",
    "LLM",
    "Answer",
    "Chunk",
    "ClaudeLLM",
    "ContextualRAG",
    "HashingEmbedder",
    "Hit",
    "get_embedder",
    "reciprocal_rank_fusion",
    "split_text",
    "tokenize",
]
