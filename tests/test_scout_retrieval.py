from urllib.parse import parse_qs, urlparse
import xml.etree.ElementTree as ET

import pytest

from trawl.scouts import BROWSER_UA, ScoutContext, fetch_pdf
from trawl.scouts import arxiv, semantic_scholar, wikipedia


def test_arxiv_search_requires_core_terms_not_modifier_phrase(monkeypatch):
    seen = {}

    def fake_xml_get(url):
        seen["url"] = url
        return ET.fromstring('<feed xmlns="http://www.w3.org/2005/Atom"/>')

    monkeypatch.setattr(arxiv, "xml_get", fake_xml_get)
    context = ScoutContext(
        anchor=["advanced", "gpu-based", "hydraulic", "erosion", "simulation"]
    )

    arxiv.scout("Advanced GPU-based hydraulic erosion simulation", context)

    query = parse_qs(urlparse(seen["url"]).query)["search_query"][0]
    assert query == "all:hydraulic AND all:erosion"


def test_semantic_scholar_uses_topic_and_question_terms(monkeypatch):
    seen = {}

    def fake_json_get(url, headers=None, backoff_base=2):
        seen["url"] = url
        return {"data": []}

    monkeypatch.setattr(
        semantic_scholar,
        "json_get",
        fake_json_get,
    )
    monkeypatch.setattr(semantic_scholar, "_last_request_at", None)
    context = ScoutContext(
        anchor=["advanced", "gpu-based", "hydraulic", "erosion", "simulation"]
    )

    semantic_scholar.scout(
        "Which hydraulic erosion models use virtual-pipes and shallow-water schemes?",
        context,
    )

    query = parse_qs(urlparse(seen["url"]).query)["query"][0]
    assert "hydraulic erosion" in query
    assert "virtual-pipes" in query
    assert "shallow-water" in query


def test_semantic_scholar_requests_are_spaced(monkeypatch):
    clock = [0.0]
    request_times = []
    monkeypatch.setattr(semantic_scholar, "monotonic", lambda: clock[0])
    monkeypatch.setattr(semantic_scholar, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(semantic_scholar, "_last_request_at", None)

    def fake_json_get(url, headers=None, backoff_base=2):
        request_times.append((clock[0], url))
        return {"data": []}

    monkeypatch.setattr(semantic_scholar, "json_get", fake_json_get)

    semantic_scholar._rate_limited_json_get("https://example.test/one")
    semantic_scholar._rate_limited_json_get("https://example.test/two")

    assert request_times[1][0] - request_times[0][0] >= semantic_scholar._REQUEST_INTERVAL


def test_semantic_scholar_sends_api_key_when_configured(monkeypatch):
    seen = {}
    monkeypatch.setenv("S2_API_KEY", "s2-secret")
    monkeypatch.setattr(semantic_scholar, "_last_request_at", None)

    def fake_json_get(url, headers=None, backoff_base=2):
        seen["headers"] = headers
        seen["backoff_base"] = backoff_base
        return {"data": []}

    monkeypatch.setattr(semantic_scholar, "json_get", fake_json_get)
    semantic_scholar._rate_limited_json_get("https://example.test/search")

    assert seen["headers"] == {"x-api-key": "s2-secret"}
    assert seen["backoff_base"] == 5


def test_semantic_scholar_omits_api_key_when_unconfigured(monkeypatch):
    seen = {}
    monkeypatch.delenv("S2_API_KEY", raising=False)
    monkeypatch.setattr(semantic_scholar, "_last_request_at", None)

    def fake_json_get(url, headers=None, backoff_base=2):
        seen["headers"] = headers
        return {"data": []}

    monkeypatch.setattr(semantic_scholar, "json_get", fake_json_get)
    semantic_scholar._rate_limited_json_get("https://example.test/search")

    assert seen["headers"] is None


def test_fetch_pdf_retries_publisher_block_with_browser_agent(monkeypatch):
    attempts = []

    def fake_http_get(url, timeout=20, ua="", headers=None, backoff_base=2):
        attempts.append(ua)
        if ua != BROWSER_UA:
            raise OSError("HTTP Error 403: Forbidden")
        return b"%PDF-1.7 real pdf"

    monkeypatch.setattr("trawl.scouts.http_get", fake_http_get)

    assert fetch_pdf("https://publisher.example/paper.pdf") == b"%PDF-1.7 real pdf"
    assert attempts == ["trawl/0.1 (research agent; +https://github.com)", BROWSER_UA]


def test_fetch_pdf_resolves_landing_page_to_declared_pdf(monkeypatch):
    requests = []

    def fake_http_get(url, timeout=20, ua="", headers=None, backoff_base=2):
        requests.append(url)
        if url.endswith("/article"):
            return (
                b'<html><head><meta name="citation_pdf_url" '
                b'content="/downloads/article.pdf"></head></html>'
            )
        return b"%PDF-1.7 resolved pdf"

    monkeypatch.setattr("trawl.scouts.http_get", fake_http_get)

    assert fetch_pdf("https://publisher.example/article") == b"%PDF-1.7 resolved pdf"
    assert requests == [
        "https://publisher.example/article",
        "https://publisher.example/downloads/article.pdf",
    ]


def test_fetch_pdf_reports_non_pdf_content(monkeypatch):
    monkeypatch.setattr(
        "trawl.scouts.http_get", lambda *_args, **_kwargs: b"<html>not a paper</html>"
    )

    with pytest.raises(ValueError, match="not a PDF"):
        fetch_pdf("https://publisher.example/article")


def test_wikipedia_discards_matches_without_topic_overlap(monkeypatch):
    def fake_json_get(url):
        if url.startswith(wikipedia.SEARCH):
            return {
                "query": {
                    "search": [
                        {"title": "Hydraulic cylinder"},
                        {"title": "Hydraulic erosion"},
                    ]
                }
            }
        if "Hydraulic_cylinder" in url:
            return {
                "extract": "A hydraulic cylinder converts fluid pressure into linear force.",
                "content_urls": {"desktop": {"page": "https://example.test/cylinder"}},
            }
        return {
            "extract": "Hydraulic erosion transports soil and sediment in flowing water.",
            "content_urls": {"desktop": {"page": "https://example.test/erosion"}},
        }

    monkeypatch.setattr(wikipedia, "json_get", fake_json_get)
    context = ScoutContext(anchor=["hydraulic", "erosion", "gpu"])

    results = wikipedia.scout("hydraulic erosion GPU simulation", context)

    assert [item.source.title for item in results] == ["Hydraulic erosion"]
