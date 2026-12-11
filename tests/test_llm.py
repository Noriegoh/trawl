import json
import io
import urllib.error

import pytest

from trawl.llm import ResponsesClient, _response_text, get_client


class _Response:
    def __init__(self, value: dict):
        self.payload = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


def test_responses_client_uses_responses_api_shape(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.data)
        seen["timeout"] = timeout
        return _Response({"output_text": "analysis output"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ResponsesClient("https://subq.example/v1/", "secret", "subq-savant-latest")
    assert client.complete("system rules", "research input", max_output_tokens=123) == "analysis output"
    assert seen["url"] == "https://subq.example/v1/responses"
    assert seen["body"] == {
        "model": "subq-savant-latest",
        "instructions": "system rules",
        "input": "research input",
        "max_output_tokens": 123,
    }
    assert seen["headers"]["Authorization"] == "Bearer secret"


def test_responses_client_can_request_json_mode(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["body"] = json.loads(request.data)
        return _Response({"output_text": '{"ok": true}'})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ResponsesClient("https://subq.example/v1", "secret", "model")

    assert client.complete("return JSON", "input", json_mode=True) == '{"ok": true}'
    assert seen["body"]["text"] == {"format": {"type": "json_object"}}


def test_responses_client_accepts_full_endpoint_without_duplicating_path(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return _Response({"output_text": "ok"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ResponsesClient("https://subq.example/v1/responses", "secret", "model")
    assert client.complete("sys", "input") == "ok"
    assert seen["url"] == "https://subq.example/v1/responses"


def test_responses_client_gives_actionable_404_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 404, "Not Found", {}, io.BytesIO(b"")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ResponsesClient("https://subq.example/v1", "secret", "model")
    with pytest.raises(RuntimeError, match="HTTP 404.*TRAWL_LLM_BASE_URL"):
        client.complete("sys", "input")


def test_responses_client_extracts_text_from_output_items(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: _Response(
            {
                "output": [
                    {"type": "reasoning", "content": []},
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "first "},
                            {"type": "output_text", "text": "second"},
                        ],
                    },
                ]
            }
        ),
    )
    client = ResponsesClient("https://subq.example/v1", "secret", "model")
    assert client.complete("sys", "input") == "first second"


def test_responses_api_missing_text_is_explicit_error():
    with pytest.raises(ValueError, match="no output text"):
        _response_text({"output": []})


def test_backend_subq_uses_configured_responses_endpoint(monkeypatch):
    monkeypatch.setenv("TRAWL_LLM_BASE_URL", "https://subq.example/v1")
    monkeypatch.setenv("TRAWL_LLM_API_KEY", "token")
    assert isinstance(get_client("subq-savant-latest", "subq"), ResponsesClient)


def test_explicit_remote_backend_requires_credentials(monkeypatch):
    monkeypatch.delenv("TRAWL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("TRAWL_LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TRAWL_LLM_BASE_URL"):
        get_client(backend="subq")


def test_auto_backend_never_falls_back_when_credentials_are_missing(monkeypatch):
    monkeypatch.delenv("TRAWL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("TRAWL_LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no long-context model configured"):
        get_client()
