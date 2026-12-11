from urllib.parse import parse_qs, urlparse
import xml.etree.ElementTree as ET

from trawl.scouts import ScoutContext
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

    def fake_json_get(url):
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

    def fake_json_get(url):
        request_times.append((clock[0], url))
        return {"data": []}

    monkeypatch.setattr(semantic_scholar, "json_get", fake_json_get)

    semantic_scholar._rate_limited_json_get("https://example.test/one")
    semantic_scholar._rate_limited_json_get("https://example.test/two")

    assert request_times[1][0] - request_times[0][0] >= semantic_scholar._REQUEST_INTERVAL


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
