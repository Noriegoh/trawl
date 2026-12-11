"""arXiv scout: searches the arXiv Atom API and extracts abstract evidence."""

from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET

from ..records import Evidence, Source
from . import ScoutContext, is_relevant, keywords, make_evidence, top_sentences, xml_get

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    anchor = ctx.anchor or terms
    modifiers = {"advanced", "gpu-based", "simulation", "simulations"}
    gate = [term for term in anchor if term not in modifiers] or anchor
    query_terms = gate[:2] or terms[:2]
    query_text = " AND ".join(f"all:{term}" for term in query_terms) or question
    query = urllib.parse.quote(query_text)
    limit = max(ctx.max_per_source * 8, 24)
    url = f"{API}?search_query={query}&start=0&max_results={limit}&sortBy=relevance"
    root = xml_get(url)
    out: list[Evidence] = []
    scoring_terms = ctx.anchor or terms
    for entry in root.findall("a:entry", NS):
        title = _text(entry.find("a:title", NS))
        summary = _text(entry.find("a:summary", NS))
        if not is_relevant(f"{title} {summary}", gate):
            continue
        link = _text(entry.find("a:id", NS))
        authors = [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)]
        year = _text(entry.find("a:published", NS))[:4]
        if ctx.min_year() and year.isdigit() and int(year) < ctx.min_year():
            continue
        arxiv_id = link.rsplit("/", 1)[-1]
        source = Source(
            url=link,
            title=title,
            kind="arxiv",
            authors=authors,
            year=year,
            snippet=summary,
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        )
        remaining = ctx.max_per_source - len(out)
        if remaining <= 0:
            break
        for sent in top_sentences(summary, scoring_terms, 1):
            out.append(make_evidence(source, sent, sent, topic=scoring_terms[0] if scoring_terms else "general"))
    return out


def _text(node: ET.Element | None) -> str:
    return " ".join((node.text or "").split()) if node is not None else ""
