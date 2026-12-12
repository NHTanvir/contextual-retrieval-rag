"""Query transformations: multi-query rewriting and HyDE (hypothetical document embeddings)."""

from __future__ import annotations

import re

from .llm import LLM

_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

MULTI_PROMPT = """Write {n} different search queries that would retrieve passages answering this question.
Vary the wording and include likely keywords. One query per line, no numbering.

Question: {query}"""

HYDE_PROMPT = """Write a short passage (3-4 sentences) that would plausibly answer the question below,
as if quoted from documentation. Do not mention that it is hypothetical.

Question: {query}"""


class MultiQuery:
    """Search the original query plus ``n`` LLM-written rewrites; RRF fuses every ranking."""

    def __init__(self, llm: LLM, n: int = 3, effort: str = "low") -> None:
        self.llm, self.n, self.effort = llm, n, effort

    def __call__(self, query: str) -> list[str]:
        raw = self.llm.complete(
            "You rewrite search queries.", MULTI_PROMPT.format(n=self.n, query=query), effort=self.effort
        )
        variants = [_MARKER.sub("", line).strip() for line in raw.splitlines()]
        unique = [v for v in dict.fromkeys(variants) if v and v.lower() != query.lower()]
        return [query, *unique[: self.n]]


class HyDE:
    """Search with the query and a hypothetical answer passage (Gao et al., 2022)."""

    def __init__(self, llm: LLM, effort: str = "low") -> None:
        self.llm, self.effort = llm, effort

    def __call__(self, query: str) -> list[str]:
        passage = self.llm.complete(
            "You write concise reference passages.", HYDE_PROMPT.format(query=query), effort=self.effort
        )
        return [query, passage] if passage else [query]
