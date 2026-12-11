"""LLM access for the analyst and writer stages.

The SubQ Savant model is the intended long-context engine. Because the
SubQ SDK is not guaranteed to be installed, backends are resolved in
order and all satisfy the same ``LLMClient`` protocol:

1. ``SubQClient``   - when the ``subq`` Python SDK is importable.
2. ``OpenAIClient`` - any OpenAI-compatible endpoint, configured through
   ``TRAWL_LLM_BASE_URL`` / ``TRAWL_LLM_API_KEY`` / ``TRAWL_LLM_MODEL``.
3. ``OfflineClient`` - deterministic, extractive fallback for smoke runs.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str: ...


class OpenAIClient:
    """Minimal OpenAI-compatible chat client using only the stdlib."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class SubQClient:
    """Adapter over the SubQ SDK when it is installed."""

    def __init__(self, model: str) -> None:
        import subq  # type: ignore[import-not-found]

        self._subq = subq
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        # The SDK surface is resolved lazily so the rest of trawl does not
        # depend on it. Adjust here when the SubQ SDK API is finalized.
        client = self._subq.Client()
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content


class OfflineClient:
    """Extractive fallback used when no model endpoint is configured.

    It never invents text: it echoes the most relevant lines of the
    evidence it is given, which keeps smoke runs grounded.
    """

    model = "offline-extractive"

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> str:
        lines = [ln for ln in user.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.lstrip().startswith(("-", ">", "*"))]
        chosen = bullets[:12] or lines[:12]
        return "\n".join(chosen)[: max_tokens * 4]


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def get_client(model: str | None = None, backend: str = "auto") -> LLMClient:
    """Resolve a backend. ``backend`` is auto | subq | openai | offline.

    ``auto`` prefers the SubQ SDK, then an OpenAI-compatible endpoint, then
    the offline extractive client. An explicit choice raises when it is not
    available instead of silently downgrading.
    """
    model = model or _env("TRAWL_LLM_MODEL") or "subq-savant-latest"
    has_subq = _has_module("subq")
    base_url = _env("TRAWL_LLM_BASE_URL")
    api_key = _env("TRAWL_LLM_API_KEY")

    if backend == "subq":
        if not has_subq:
            raise RuntimeError("backend 'subq' selected but the subq SDK is not installed")
        return SubQClient(model)
    if backend == "openai":
        if not (base_url and api_key):
            raise RuntimeError(
                "backend 'openai' needs TRAWL_LLM_BASE_URL and TRAWL_LLM_API_KEY"
            )
        return OpenAIClient(base_url, api_key, model)
    if backend == "offline":
        return OfflineClient()

    if has_subq:
        return SubQClient(model)
    if base_url and api_key:
        return OpenAIClient(base_url, api_key, model)
    return OfflineClient()


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None
