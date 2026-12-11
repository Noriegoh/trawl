"""Scouting fan-out: run scouts over plan sub-questions, merge evidence."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .evidence import EvidenceStore
from .records import Evidence, ResearchPlan, SubQuestion
from .scouts import ScoutContext, keywords
from .scouts import arxiv, github, semantic_scholar, web, wikipedia
from .scouts import pdf as pdf_scout

ScoutFn = Callable[[str, ScoutContext], list[Evidence]]

SCOUTS: dict[str, ScoutFn] = {
    "arxiv": arxiv.scout,
    "wikipedia": wikipedia.scout,
    "semantic_scholar": semantic_scholar.scout,
    "github": github.scout,
    "web": web.scout,
}


@dataclass
class ScoutReport:
    store: EvidenceStore
    errors: list[str] = field(default_factory=list)
    per_source: dict[str, int] = field(default_factory=dict)


def run_scouts(
    plan: ResearchPlan,
    enabled: list[str] | None = None,
    pdf_paths: list[Path] | None = None,
    max_per_source: int = 3,
    workers: int = 6,
    max_sources: int = 0,
    recency_years: int = 0,
    allowed_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    must_include: list[str] | None = None,
) -> ScoutReport:
    if enabled is None:
        enabled = list(SCOUTS)
    anchor = keywords(plan.instruction)
    ctx = ScoutContext(max_per_source=max_per_source, anchor=anchor, recency_years=recency_years)
    store = EvidenceStore(
        max_sources=max_sources,
        allowed_domains=allowed_domains or [],
        exclude_domains=exclude_domains or [],
    )
    report = ScoutReport(store=store)

    # Trusted seeds are fetched directly (PDF URLs or pages) before searching.
    for seed in must_include or []:
        _seed(seed, anchor, ctx, store, report)

    jobs: list[tuple[str, SubQuestion, ScoutFn | None, Path | None]] = []
    for sq in plan.sub_questions:
        # Anchor the search on the instruction unless the sub-question is
        # already on-topic (shares a term with it).
        on_topic = any(t in sq.question.lower() for t in anchor)
        query = sq.question if on_topic else f"{plan.instruction} ({sq.question})"
        for name in enabled:
            fn = SCOUTS.get(name)
            if fn:
                jobs.append((name, SubQuestion(sq.id, query, sq.rationale), fn, None))
        for path in pdf_paths or []:
            jobs.append(("pdf", SubQuestion(sq.id, query, sq.rationale), None, path))

    results: dict[int, list[Evidence] | Exception] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_one, name, sq.question, fn, path, ctx): index
            for index, (name, sq, fn, path) in enumerate(jobs)
        }
        for future in as_completed(futures):
            try:
                results[futures[future]] = future.result()
            except Exception as exc:  # scout failures must not kill the run
                results[futures[future]] = exc

    # Commit results in job order, not network completion order. This keeps
    # source-budget selection reproducible across runs.
    for index, (name, sq, _, _) in enumerate(jobs):
        result = results[index]
        if isinstance(result, Exception):
            report.errors.append(f"{name} [{sq.id}]: {result}")
            continue
        items = result
        added = sum(1 for item in items if store.add(item))
        report.per_source[name] = report.per_source.get(name, 0) + added

    report.errors.extend(ctx.errors)
    return report


def _run_one(
    name: str, question: str, fn: ScoutFn | None, path: Path | None, ctx: ScoutContext
) -> list[Evidence]:
    if path is not None:
        return pdf_scout.scout_file(path, question, ctx)[: ctx.max_per_source]
    assert fn is not None
    return fn(question, ctx)[: ctx.max_per_source]


def _seed(
    url: str, anchor: list[str], ctx: ScoutContext, store: EvidenceStore, report: ScoutReport
) -> None:
    """Fetch a trusted seed URL directly into the evidence store."""
    question = " ".join(anchor)
    try:
        if url.lower().endswith(".pdf"):
            items = pdf_scout.scout_url(url, question, ctx)
        else:
            items = _page_evidence(url, anchor, ctx)
    except Exception as exc:  # a bad seed must not kill the run
        report.errors.append(f"seed {url}: {exc}")
        return
    added = sum(1 for item in items if store.add(item))
    report.per_source["seed"] = report.per_source.get("seed", 0) + added


def _page_evidence(url: str, anchor: list[str], ctx: ScoutContext) -> list[Evidence]:
    from .scouts import Source, http_get, is_relevant, make_evidence, top_sentences

    page = http_get(url, timeout=60).decode("utf-8", errors="replace")
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", page)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    if not is_relevant(text, anchor):
        return []
    source = Source(url=url, title=url.rsplit("/", 1)[-1] or url, kind="web")
    return [
        make_evidence(source, sent, sent, topic=anchor[0] if anchor else "general")
        for sent in top_sentences(text, anchor, ctx.max_per_source * 2)
    ]
