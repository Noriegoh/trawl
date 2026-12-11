"""GitHub scout: finds repositories whose README describes the topic."""

from __future__ import annotations

import os
import urllib.parse

from ..records import Evidence, Source
from . import ScoutContext, http_get, json_get, keywords, make_evidence, top_sentences

SEARCH = "https://api.github.com/search/repositories?sort=stars&per_page={limit}&q="


def scout(question: str, ctx: ScoutContext) -> list[Evidence]:
    terms = keywords(question)
    url = SEARCH.format(limit=ctx.max_per_source * 2) + urllib.parse.quote(" ".join(terms[:4]) or question)
    if os.environ.get("GITHUB_TOKEN"):
        # Unauthenticated search is rate limited to a few requests per minute.
        pass
    data = json_get(url)
    out: list[Evidence] = []
    for repo in data.get("items", []):
        remaining = ctx.max_per_source - len(out)
        if remaining <= 0:
            break
        readme = _readme(repo["full_name"], repo.get("default_branch", "main"))
        if not readme:
            continue
        source = Source(
            url=repo["html_url"],
            title=repo["full_name"],
            kind="github",
            authors=[repo["owner"]["login"]],
            year=(repo.get("updated_at") or "")[:4],
        )
        for sent in top_sentences(readme, ctx.anchor or terms, 1):
            out.append(make_evidence(source, sent, sent, topic=(ctx.anchor or terms or ["general"])[0]))
    return out


def _readme(full_name: str, branch: str) -> str:
    for name in ("README.md", "README.rst", "readme.md"):
        url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{name}"
        try:
            return http_get(url).decode("utf-8", errors="replace")
        except Exception:
            continue
    return ""
