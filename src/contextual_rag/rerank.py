"""LLM reranking: Claude scores each fused candidate for relevance to the query."""

from __future__ import annotations

import json
import re

from .llm import LLM

SYSTEM = "You are a search relevance judge."
PROMPT = """Score how well each passage answers the query, from 0 (irrelevant) to 10 (answers it directly).

<query>{query}</query>

{passages}

Reply with only a JSON object mapping passage number to score, for example {{"1": 7, "2": 0}}."""


def parse_scores(raw: str) -> dict[int, float]:
    """Pull ``{"1": 7, ...}`` out of a model reply; malformed entries are skipped."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    scores: dict[int, float] = {}
    for key, value in data.items():
        try:
            scores[int(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return scores


class LLMReranker:
    """Reorders hits by Claude relevance scores; unscored hits keep their fused order at the end."""

    def __init__(self, llm: LLM, effort: str = "low") -> None:
        self.llm = llm
        self.effort = effort

    def rerank(self, query: str, hits: list) -> list:
        if len(hits) < 2:
            return hits
        passages = "\n\n".join(
            f'<passage id="{n}">\n{hit.chunk.text}\n</passage>' for n, hit in enumerate(hits, 1)
        )
        raw = self.llm.complete(
            SYSTEM, PROMPT.format(query=query, passages=passages), effort=self.effort, max_tokens=4000
        )
        scores = parse_scores(raw)
        order = sorted(range(len(hits)), key=lambda i: (-scores.get(i + 1, -1.0), i))
        return [hits[i] for i in order]
