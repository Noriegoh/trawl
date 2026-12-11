"""Model access through the OpenAI-compatible Responses API.

SubQ Savant is accessed with the same HTTP ``/responses`` interface; there
is no SubQ-specific Python SDK dependency. Configure the endpoint and key via
``TRAWL_LLM_BASE_URL`` and ``TRAWL_LLM_API_KEY``. OfflineClient is available
for deterministic plumbing tests when no endpoint is configured.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str: ...


class ResponsesClient:
    """Minimal OpenAI-compatible Responses API client using only stdlib."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        payload = {
            "model": self.model,
            "instructions": system,
            "input": user,
            "max_output_tokens": max_tokens,
        }
        req = urllib.request.Request(
            f"{self.base_url}/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _response_text(data)


def _response_text(data: dict) -> str:
    """Extract text from Responses API output, including endpoints without output_text."""
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    chunks: list[str] = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            if content.get("type") in ("output_text", "text") and isinstance(
                content.get("text"), str
            ):
                chunks.append(content["text"])
    if chunks:
        return "".join(chunks)
    raise ValueError("Responses API response contained no output text")


class OfflineClient:
    """Extractive fallback used when no model endpoint is configured."""

    model = "offline-extractive"

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        lines = [ln for ln in user.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.lstrip().startswith(("-", ">", "*"))]
        chosen = bullets[:12] or lines[:12]
        return "\n".join(chosen)[: max_tokens * 4]


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def get_client(model: str | None = None, backend: str = "auto") -> LLMClient:
    """Resolve backend: auto | subq | openai | offline.

    ``subq`` and ``openai`` both use the configured Responses API endpoint.
    Explicit remote backends fail clearly if endpoint credentials are absent.
    """
    model = model or _env("TRAWL_LLM_MODEL") or "subq-savant-latest"
    base_url = _env("TRAWL_LLM_BASE_URL")
    api_key = _env("TRAWL_LLM_API_KEY")

    if backend == "offline":
        return OfflineClient()
    if backend not in ("auto", "subq", "openai"):
        raise ValueError(f"unknown model backend {backend!r}")
    if backend in ("subq", "openai") and not (base_url and api_key):
        raise RuntimeError(
            f"backend {backend!r} needs TRAWL_LLM_BASE_URL and TRAWL_LLM_API_KEY"
        )
    if base_url and api_key:
        return ResponsesClient(base_url, api_key, model)
    if backend == "auto":
        return OfflineClient()
    raise RuntimeError(f"backend {backend!r} is not configured")
