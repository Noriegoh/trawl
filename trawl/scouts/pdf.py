"""PDF ingestion: local PDFs or PDF URLs, extracted into evidence.

Uses pypdf when installed; otherwise falls back to a raw text extraction
that works for uncompressed text streams only.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from ..records import Evidence, Source
from . import ScoutContext, http_get, keywords, make_evidence, top_sentences


def scout_file(path: Path, question: str, ctx: ScoutContext) -> list[Evidence]:
    data = path.read_bytes()
    return _extract(data, Source(url=path.resolve().as_uri(), title=path.name, kind="pdf"), question, ctx)


def scout_url(url: str, question: str, ctx: ScoutContext) -> list[Evidence]:
    data = http_get(url, timeout=60)
    return _extract(data, Source(url=url, title=url.rsplit("/", 1)[-1], kind="pdf"), question, ctx)


def _extract(data: bytes, source: Source, question: str, ctx: ScoutContext) -> list[Evidence]:
    text = _pdf_text(data)
    terms = keywords(question)
    out: list[Evidence] = []
    for sent in top_sentences(text, ctx.anchor or terms, ctx.max_per_source):
        out.append(make_evidence(source, sent, sent, topic=terms[0] if terms else "general"))
    return out


def _pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raw = data.decode("latin-1", errors="ignore")
        chunks = re.findall(r"\((.*?)\)\s*Tj", raw, re.DOTALL)
        return " ".join(chunks)
