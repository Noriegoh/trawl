"""Wikipedia scout: searches article titles and extracts relevant paragraphs."""

from __future__ import annotations

import urllib.parse

from ..records import Evidence, Source
from . import ScoutContext, is_relevant, json_get, keywords, make_evidence, top_sentences

SEARCH = "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch="
SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    search = json_get(SEARCH + urllib.parse.quote(" ".join(terms[:4]) or question))
    out: list[Evidence] = []
    for hit in search.get("query", {}).get("search", []):
        remaining = ctx.max_per_source - len(out)
        if remaining <= 0:
            break
        title = hit["title"]
        page = json_get(SUMMARY + urllib.parse.quote(title.replace(" ", "_")))
        extract = page.get("extract", "")
        url = page.get("content_urls", {}).get("desktop", {}).get("page", "")
        if not extract or not url or not is_relevant(
            f"{title} {extract}", ctx.anchor or terms
        ):
            continue
        source = Source(url=url, title=title, kind="wikipedia")
        for sent in top_sentences(extract, ctx.anchor or terms, 1):
            out.append(make_evidence(source, sent, sent, topic=(ctx.anchor or terms or ["general"])[0]))
    return out
