"""Discover, hydrate, and persist the full-text paper corpus for analysis."""

from __future__ import annotations

import json
from pathlib import Path

from .evidence import EvidenceStore
from .records import PaperDocument, Source
from .scouts import fetch_pdf
from .scouts import pdf as pdf_scout
from .scouts import keywords

MAX_CHARS_PER_PAPER = 120_000
PASSAGES_PER_PAPER = 5


def collect_papers(
    store: EvidenceStore,
    local_pdf_paths: list[Path],
    instruction: str,
    limit: int,
    existing: list[PaperDocument] | None = None,
) -> tuple[list[PaperDocument], list[str]]:
    """Fetch full text for unique discovered papers and extract page evidence.

    Locally supplied PDFs are prioritized. Remote arXiv PDFs are derived from
    their abstract URLs; Semantic Scholar PDFs are used only when the API
    identifies an open-access PDF. A missing PDF retains an explicit
    abstract-only record instead of being presented as a full paper.
    """
    documents = list(existing or [])
    known_urls = {paper.source.url for paper in documents}
    errors: list[str] = []
    terms = keywords(instruction)
    for path in local_pdf_paths:
        if len(documents) >= limit:
            errors.append(f"paper limit {limit} reached; skipped local PDF {path}")
            continue
        url = path.resolve().as_uri()
        if url in known_urls:
            continue
        source = Source(url=url, title=path.name, kind="pdf")
        try:
            paper = pdf_scout.read_document(
                path.read_bytes(), source, "", max_chars=MAX_CHARS_PER_PAPER
            )
        except Exception as exc:
            errors.append(f"full text {path}: {exc}")
            continue
        _record_parser_warnings(paper, errors)
        if paper.text_status == "abstract_only":
            errors.append(f"full text {path}: no extractable PDF text")
        _add_paper(paper, documents, known_urls, store, terms)

    for source in _discovered_sources(store):
        if len(documents) >= limit:
            break
        if source.url in known_urls:
            continue
        paper = _abstract_only(source)
        if source.pdf_url:
            try:
                data = fetch_pdf(source.pdf_url, timeout=60)
                paper = pdf_scout.read_document(
                    data,
                    source,
                    source.snippet,
                    max_chars=MAX_CHARS_PER_PAPER,
                )
                _record_parser_warnings(paper, errors)
                if paper.text_status == "abstract_only":
                    errors.append(f"full text {source.title}: downloaded PDF had no extractable text")
            except Exception as exc:
                errors.append(f"full text {source.title}: {exc}")
        else:
            errors.append(f"full text {source.title}: no open-access PDF URL; using abstract only")
        _add_paper(paper, documents, known_urls, store, terms)

    return documents, errors


def save_corpus(directory: Path, papers: list[PaperDocument]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "id": paper.id,
            "source": {
                "url": paper.source.url,
                "pdf_url": paper.source.pdf_url,
                "title": paper.source.title,
                "kind": paper.source.kind,
                "authors": paper.source.authors,
                "year": paper.source.year,
            },
            "abstract": paper.abstract,
            "full_text": paper.full_text,
            "page_count": paper.page_count,
            "text_status": paper.text_status,
            "parser_warnings": paper.parser_warnings,
        }
        for paper in papers
    ]
    (directory / "papers.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (directory / "papers.md").write_text(to_markdown(papers), encoding="utf-8")


def to_markdown(papers: list[PaperDocument]) -> str:
    lines = ["# Paper corpus", ""]
    if not papers:
        return "\n".join(lines + ["_No papers were available to analyze._", ""])
    for paper in papers:
        lines += [
            f"## {paper.id}: {paper.source.title}",
            "",
            f"- **Text available:** {paper.text_status}",
            f"- **Pages:** {paper.page_count}",
            f"- **Authors:** {', '.join(paper.source.authors) or 'unknown'}",
            f"- **Year:** {paper.source.year or 'unknown'}",
            f"- **Source:** {paper.source.url}",
        ]
        if paper.parser_warnings:
            lines.append(
                f"- **PDF parser warnings:** {len(paper.parser_warnings)} "
                f"(first: {paper.parser_warnings[0]})"
            )
        if paper.abstract:
            lines += ["", f"**Abstract:** {paper.abstract}"]
        lines.append("")
    return "\n".join(lines)


def _discovered_sources(store: EvidenceStore) -> list[Source]:
    """Unique papers, best first: open-access PDFs, then arXiv, then credibility."""
    sources: dict[str, tuple[float, Source]] = {}
    for evidence in store:
        source = evidence.source
        if source.kind not in ("arxiv", "semantic_scholar"):
            continue
        priority = (
            (2.0 if source.pdf_url else 0.0)
            + (1.0 if source.kind == "arxiv" else 0.0)
            + evidence.credibility
        )
        current = sources.get(source.url)
        if current is None or priority > current[0]:
            sources[source.url] = (priority, source)
    return [source for _, source in sorted(sources.values(), key=lambda item: -item[0])]


def _abstract_only(source: Source) -> PaperDocument:
    import hashlib

    digest = hashlib.sha1(source.url.encode("utf-8")).hexdigest()[:10]
    return PaperDocument(
        id=f"P{digest}",
        source=source,
        abstract=source.snippet,
        full_text="",
        page_count=0,
        text_status="abstract_only",
    )


def _add_paper(
    paper: PaperDocument,
    documents: list[PaperDocument],
    known_urls: set[str],
    store: EvidenceStore,
    terms: list[str],
) -> None:
    documents.append(paper)
    known_urls.add(paper.source.url)
    for evidence in pdf_scout.document_evidence(paper, terms, PASSAGES_PER_PAPER):
        store.add(evidence)


def _record_parser_warnings(paper: PaperDocument, errors: list[str]) -> None:
    if paper.parser_warnings:
        errors.append(
            f"full text {paper.source.title}: PDF parsed with "
            f"{len(paper.parser_warnings)} warning(s): {paper.parser_warnings[0]}"
        )
