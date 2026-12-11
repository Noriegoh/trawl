"""Model access through the OpenAI-compatible Responses API.

SubQ Savant is accessed with the same HTTP ``/responses`` interface; there
is no SubQ-specific Python SDK dependency. Configure the endpoint and key via
``TRAWL_LLM_BASE_URL`` and ``TRAWL_LLM_API_KEY``. A missing endpoint is an
error; trawl never silently substitutes extraction or a shorter-context model.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        system: str,
        user: str,
        max_output_tokens: int | None = 4096,
    ) -> str: ...


class LLMError(RuntimeError):
    """A configured model endpoint failed to complete a request."""


class ResponsesClient:
    """Minimal OpenAI-compatible Responses API client using only stdlib."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint_url = (
            self.base_url
            if self.base_url.endswith("/responses")
            else f"{self.base_url}/responses"
        )
        self.api_key = api_key
        self.model = model

    def complete(
        self,
        system: str,
        user: str,
        max_output_tokens: int | None = 4096,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "instructions": system,
            "input": user,
        }
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise LLMError(
                    "Responses API returned HTTP 404. Check TRAWL_LLM_BASE_URL: "
                    "use the API base (usually ending in /v1), or provide the "
                    "full /responses URL. trawl sends POST to that Responses endpoint."
                ) from exc
            if json_mode and exc.code == 400:
                raise LLMError(
                    "Responses API returned HTTP 400 for JSON mode. Check the "
                    "model and whether the endpoint supports text.format "
                    "json_object."
                ) from exc
            raise LLMError(
                f"Responses API returned HTTP {exc.code} ({exc.reason}). "
                "Check the endpoint, model name, and API access."
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f"Could not reach the Responses API: {exc}") from exc

        try:
            data = json.loads(body)
            return _response_text(data)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LLMError(f"Invalid Responses API response: {exc}") from exc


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


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def get_client(model: str | None = None, backend: str = "auto") -> LLMClient:
    """Resolve a Responses API endpoint; never downgrade to a local model.

    ``subq`` and ``openai`` both use the configured Responses API endpoint.
    ``auto`` also uses that endpoint, and fails clearly if credentials are
    absent. It does not choose an alternative model.
    """
    model = model or _env("TRAWL_LLM_MODEL") or "subq-savant-latest"
    base_url = _env("TRAWL_LLM_BASE_URL")
    api_key = _env("TRAWL_LLM_API_KEY")

    if backend not in ("auto", "subq", "openai"):
        raise ValueError(f"unknown model backend {backend!r}")
    if not (base_url and api_key):
        if backend == "auto":
            raise RuntimeError(
                "no long-context model configured; set TRAWL_LLM_BASE_URL and "
                "TRAWL_LLM_API_KEY (and TRAWL_LLM_MODEL if needed)"
            )
        raise RuntimeError(
            f"backend {backend!r} needs TRAWL_LLM_BASE_URL and TRAWL_LLM_API_KEY"
        )
    return ResponsesClient(base_url, api_key, model)
