"""Semantic Scholar scout: searches the Graph API for papers and abstracts."""

from __future__ import annotations

import urllib.parse

from ..records import Evidence, Source
from . import ScoutContext, is_relevant, json_get, keywords, make_evidence, top_sentences

API = (
    "https://api.semanticscholar.org/graph/v1/paper/search"
    "?fields=title,abstract,url,authors,year,venue,openAccessPdf&limit={limit}&query="
)


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    url = API.format(limit=ctx.max_per_source * 2) + urllib.parse.quote(" ".join(terms[:5]) or question)
    data = json_get(url)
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
