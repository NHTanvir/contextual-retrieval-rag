"""Claude client used for chunk context and grounded answers."""

from __future__ import annotations

import os
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}


class LLM(Protocol):
    """Minimal completion interface; any object with this method works."""

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        cache_prefix: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
    ) -> str: ...


class ClaudeLLM:
    """Anthropic Messages API wrapper (reads ``ANTHROPIC_API_KEY``)."""

    def __init__(self, model: str | None = None, client=None) -> None:
        import anthropic

        self.model = model or os.environ.get("CONTEXTUAL_RAG_MODEL", DEFAULT_MODEL)
        self.client = client or anthropic.Anthropic()

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000) -> str:
        content = []
        if cache_prefix:
            content.append({"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": prompt})
        extra: dict = {}
        if effort and not self.model.startswith("claude-haiku"):
            extra["output_config"] = {"effort": effort}
        if self.model in FALLBACK_MODELS:
            extra["betas"] = ["server-side-fallback-2026-07-01"]
            extra["fallbacks"] = "default"
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            **extra,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"{self.model} declined the request")
        return "".join(b.text for b in response.content if b.type == "text").strip()
