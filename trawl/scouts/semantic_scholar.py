"""Semantic Scholar scout: searches the Graph API for papers and abstracts."""

from __future__ import annotations

import os
import urllib.parse
from threading import Lock
from time import monotonic, sleep

from ..records import Evidence, Source
from . import ScoutContext, is_relevant, json_get, keywords, make_evidence, top_sentences

API = (
    "https://api.semanticscholar.org/graph/v1/paper/search"
    "?fields=title,abstract,url,authors,year,venue,openAccessPdf&limit={limit}&query="
)
_REQUEST_INTERVAL = 1.0
_REQUEST_LOCK = Lock()
_last_request_at: float | None = None


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    modifiers = {"advanced", "simulation", "simulations"}
    topic_terms = [term for term in ctx.anchor if term not in modifiers]
    query_terms = list(dict.fromkeys([*topic_terms, *terms]))[:8]
    query = " ".join(query_terms) or question
    url = API.format(limit=ctx.max_per_source * 4) + urllib.parse.quote(query)
    data = _rate_limited_json_get(url)
    out: list[Evidence] = []
    scoring_terms = ctx.anchor or terms
    for paper in data.get("data", []):
        abstract = paper.get("abstract") or ""
        link = paper.get("url") or ""
        if not abstract or not link:
            continue
        if not is_relevant(f"{paper.get('title', '')} {abstract}", ctx.anchor or terms):
            continue
        year = str(paper.get("year") or "")
        if ctx.min_year() and year.isdigit() and int(year) < ctx.min_year():
            continue
        source = Source(
            url=link,
            title=paper.get("title", ""),
            kind="semantic_scholar",
            authors=[a.get("name", "") for a in paper.get("authors", [])],
            year=str(paper.get("year") or ""),
            snippet=abstract,
            pdf_url=(paper.get("openAccessPdf") or {}).get("url", ""),
        )
        remaining = ctx.max_per_source - len(out)
        if remaining <= 0:
            break
        for sent in top_sentences(abstract, scoring_terms, 1):
            out.append(make_evidence(source, sent, sent, topic=scoring_terms[0] if scoring_terms else "general"))
    return out


def _rate_limited_json_get(url: str) -> dict:
    global _last_request_at
    api_key = os.environ.get("S2_API_KEY", "").strip()
    headers = {"x-api-key": api_key} if api_key else None
    with _REQUEST_LOCK:
        now = monotonic()
        if _last_request_at is not None:
            wait = _REQUEST_INTERVAL - (now - _last_request_at)
            if wait > 0:
                sleep(wait)
        _last_request_at = monotonic()
        # Unauthenticated Graph API access is strictly rate limited; back off
        # longer than the default before retrying a 429.
        return json_get(url, headers=headers, backoff_base=5)
