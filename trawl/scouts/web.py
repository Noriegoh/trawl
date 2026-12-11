"""Web scout: general web search.

Search engines block unauthenticated programmatic access (DuckDuckGo and
Mojeek serve challenges, Bing returns unrelated pages without cookies).
Rather than silently harvesting junk, this scout requires a key:

    TAVILY_API_KEY   - Tavily search

The arXiv, Wikipedia, Semantic Scholar and GitHub scouts need no key.
"""

from __future__ import annotations

import html
import json
import os
import re
import urllib.request

from ..records import Evidence, Source
from . import ScoutContext, http_get, is_relevant, keywords, make_evidence, top_sentences

TAVILY = "https://api.tavily.com/search"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("web scout needs TAVILY_API_KEY (arxiv/wikipedia need no key)")

    terms = keywords(question)
    query = " ".join((ctx.anchor or terms)[:5]) or question
    out: list[Evidence] = []
    for url, title in _tavily(query, api_key, ctx):
        remaining = ctx.max_per_source - len(out)
        if remaining <= 0:
            break
        try:
            page = http_get(url, ua=BROWSER_UA).decode("utf-8", errors="replace")
        except Exception:
            continue
        text = _strip_html(page)
        if not is_relevant(f"{title} {text}", ctx.anchor or terms):
            continue
        source = Source(url=url, title=title, kind="web")
        for sent in top_sentences(text, ctx.anchor or terms, 1):
            out.append(make_evidence(source, sent, sent, topic=(ctx.anchor or terms or ["general"])[0]))
    return out


def _tavily(query: str, api_key: str, ctx: ScoutContext) -> list[tuple[str, str]]:
    payload = json.dumps(
        {"api_key": api_key, "query": query, "max_results": ctx.max_per_source}
    ).encode()
    req = urllib.request.Request(
        TAVILY, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return [(r["url"], r.get("title", r["url"])) for r in data.get("results", [])]


def _strip_html(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    return re.sub(r"\s+", " ", html.unescape(page))
