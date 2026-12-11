"""PDF extraction shared by local-file scouts and paper-corpus hydration."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import threading
from pathlib import Path

from ..records import Evidence, PaperDocument, Source
from . import ScoutContext, http_get, keywords, relevance, sentences

_PYPDF_LOG_LOCK = threading.Lock()


def scout_file(path: Path, question: str, ctx: ScoutContext) -> list[Evidence]:
    document = read_document(
        path.read_bytes(),
        Source(url=path.resolve().as_uri(), title=path.name, kind="pdf"),
        abstract="",
    )
    return document_evidence(document, ctx.anchor or keywords(question), ctx.max_per_source)


def scout_url(url: str, question: str, ctx: ScoutContext) -> list[Evidence]:
    data = http_get(url, timeout=60)
    document = read_document(
        data,
        Source(url=url, title=url.rsplit("/", 1)[-1], kind="pdf"),
        abstract="",
    )
    return document_evidence(document, ctx.anchor or keywords(question), ctx.max_per_source)


def read_document(
    data: bytes, source: Source, abstract: str, max_chars: int = 120_000
) -> PaperDocument:
    parser_warnings: list[str] = []
    raw_pages = _pdf_pages_with_warnings(data, parser_warnings)
    pages: list[str] = []
    remaining = max_chars
    truncated = False
    for page in raw_pages:
        if remaining <= 0:
            truncated = True
            break
        if len(page) > remaining:
            pages.append(page[:remaining])
            truncated = True
            break
        pages.append(page)
        remaining -= len(page)
    full_text = "\n\f\n".join(
        f"[page {number}]\n{text.strip()}" for number, text in enumerate(pages, start=1)
    )
    digest = hashlib.sha1(source.url.encode("utf-8")).hexdigest()[:10]
    return PaperDocument(
        id=f"P{digest}",
        source=source,
        abstract=abstract,
        full_text=full_text,
        page_count=len(raw_pages),
        text_status=(
            "truncated"
            if truncated
            else "full_text" if any(page.strip() for page in pages) else "abstract_only"
        ),
        parser_warnings=parser_warnings,
    )


def document_evidence(
    document: PaperDocument, terms: list[str], limit: int
) -> list[Evidence]:
    candidates: list[tuple[int, int, str]] = []
    for page_number, page in enumerate(document.pages, start=1):
        page_text = re.sub(r"^\[page \d+\]\s*", "", page)
        candidates.extend(
            (relevance(sentence, terms), page_number, sentence)
            for sentence in sentences(page_text)
            if relevance(sentence, terms) > 0
        )
    candidates.sort(key=lambda item: (-item[0], item[1], len(item[2])))
    selected: list[Evidence] = []
    seen_pages: set[int] = set()
    topic = terms[0] if terms else "general"
    for _, page_number, sentence in candidates:
        if page_number in seen_pages:
            continue
        seen_pages.add(page_number)
        selected.append(
            Evidence(
                id="",
                claim=sentence,
                quote=sentence,
                source=document.source,
                credibility=0.8 if document.source.kind == "pdf" else 0.9,
                topic=topic,
                page=page_number,
            )
        )
        if len(selected) >= limit:
            break
    return selected


def _pdf_pages(data: bytes) -> list[str]:
    if b"%PDF-" not in data[:1024]:
        raise ValueError("downloaded content is not a PDF (missing PDF header)")
    if b"%%EOF" not in data[-4096:]:
        raise ValueError("PDF appears truncated (missing EOF marker)")
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PDF extraction requires pypdf; install trawl with its declared dependencies"
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    return [page.extract_text() or "" for page in reader.pages]


def _pdf_pages_with_warnings(data: bytes, warnings: list[str]) -> list[str]:
    logger = logging.getLogger("pypdf")
    handler = _ParserWarningHandler(warnings)
    with _PYPDF_LOG_LOCK:
        previous_level = logger.level
        previous_propagate = logger.propagate
        previous_handlers = logger.handlers[:]
        for previous in previous_handlers:
            logger.removeHandler(previous)
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        try:
            return _pdf_pages(data)
        finally:
            logger.removeHandler(handler)
            for previous in previous_handlers:
                logger.addHandler(previous)
            logger.setLevel(previous_level)
            logger.propagate = previous_propagate


class _ParserWarningHandler(logging.Handler):
    def __init__(self, messages: list[str]) -> None:
        super().__init__(logging.WARNING)
        self.messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())
