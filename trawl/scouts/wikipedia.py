"""Wikipedia scout: searches article titles and extracts relevant paragraphs."""

from __future__ import annotations

import urllib.parse

from ..records import Evidence, Source
from . import ScoutContext, json_get, keywords, make_evidence, top_sentences

SEARCH = "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch="
SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    search = json_get(SEARCH + urllib.parse.quote(" ".join(terms[:4]) or question))
    out: list[Evidence] = []
    for hit in search.get("query", {}).get("search", [])[: ctx.max_per_source]:
        title = hit["title"]
        page = json_get(SUMMARY + urllib.parse.quote(title.replace(" ", "_")))
        extract = page.get("extract", "")
        url = page.get("content_urls", {}).get("desktop", {}).get("page", "")
        if not extract or not url:
            continue
        source = Source(url=url, title=title, kind="wikipedia")
        for sent in top_sentences(extract, terms, ctx.max_per_source):
            out.append(make_evidence(source, sent, sent, topic=terms[0] if terms else "general"))
    return out
