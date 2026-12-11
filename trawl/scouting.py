"""Scouting fan-out: run scouts over plan sub-questions, merge evidence."""

from __future__ import annotations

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
) -> ScoutReport:
    enabled = enabled or list(SCOUTS)
    anchor = keywords(plan.instruction)
    ctx = ScoutContext(max_per_source=max_per_source, anchor=anchor)
    store = EvidenceStore()
    report = ScoutReport(store=store)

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

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_one, name, sq.question, fn, path, ctx): (name, sq)
            for name, sq, fn, path in jobs
        }
        for future in as_completed(futures):
            name, sq = futures[future]
            try:
                items = future.result()
            except Exception as exc:  # scout failures must not kill the run
                report.errors.append(f"{name} [{sq.id}]: {exc}")
                continue
            added = sum(1 for item in items if store.add(item))
            report.per_source[name] = report.per_source.get(name, 0) + added

    report.errors.extend(ctx.errors)
    return report


def _run_one(
    name: str, question: str, fn: ScoutFn | None, path: Path | None, ctx: ScoutContext
) -> list[Evidence]:
    if path is not None:
        return pdf_scout.scout_file(path, question, ctx)
    assert fn is not None
    return fn(question, ctx)
