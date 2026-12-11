"""Scout registry and shared source-fetching helpers."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime

from ..records import Evidence, Source
from ..evidence import KIND_CREDIBILITY

USER_AGENT = "trawl/0.1 (research agent; +https://github.com)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)
PDF_MAGIC = b"%PDF-"
_CITATION_PDF = re.compile(
    rb'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)',
    re.IGNORECASE,
)
_PDF_HREF = re.compile(rb'href=["\']([^"\']+\.pdf[^"\']*)["\']', re.IGNORECASE)


@dataclass
class ScoutContext:
    max_per_source: int = 3
    anchor: list[str] = field(default_factory=list)
    recency_years: int = 0  # 0 = any year
    errors: list[str] = field(default_factory=list)

    def min_year(self) -> int:
        if not self.recency_years:
            return 0
        return datetime.now().year - self.recency_years


def http_get(
    url: str,
    timeout: int = 20,
    ua: str = USER_AGENT,
    headers: dict[str, str] | None = None,
    backoff_base: int = 2,
) -> bytes:
    """GET with retry/backoff for rate limits (429) and transient 5xx."""
    request_headers = {"User-Agent": ua, **(headers or {})}
    req = urllib.request.Request(url, headers=request_headers)
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503):
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        time.sleep(backoff_base ** attempt)
    assert last is not None
    raise last


def fetch_pdf(url: str, timeout: int = 60) -> bytes:
    """Download a PDF, resolving HTML landing pages and publisher blocks.

    Publishers often reject non-browser agents (403) or serve the article
    landing page instead of the PDF. Try the normal agent, then a browser
    agent, and if the response is HTML look for a declared PDF URL.
    """
    attempts = [(USER_AGENT, {}), (BROWSER_UA, {"Accept": "application/pdf,*/*"})]
    last: Exception | None = None
    for ua, headers in attempts:
        try:
            data = http_get(url, timeout=timeout, ua=ua, headers=headers)
        except Exception as exc:  # try the next agent on 403/timeouts
            last = exc
            continue
        if data.startswith(PDF_MAGIC):
            return data
        resolved = _pdf_from_html(data, url)
        if resolved and resolved != url:
            try:
                resolved_data = http_get(resolved, timeout=timeout, ua=BROWSER_UA)
            except Exception as exc:
                last = exc
                continue
            if resolved_data.startswith(PDF_MAGIC):
                return resolved_data
        last = ValueError("downloaded content is not a PDF (missing PDF header)")
    assert last is not None
    raise last


def _pdf_from_html(data: bytes, base_url: str) -> str:
    for pattern in (_CITATION_PDF, _PDF_HREF):
        match = pattern.search(data)
        if match:
            href = match.group(1).decode("utf-8", errors="replace")
            return urllib.parse.urljoin(base_url, href)
    return ""


def make_evidence(source: Source, claim: str, quote: str, topic: str) -> Evidence:
    return Evidence(
        id="",
        claim=claim,
        quote=quote.strip(),
        source=source,
        credibility=KIND_CREDIBILITY.get(source.kind, 0.5),
        topic=topic,
    )


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 40]


def relevance(text: str, terms: list[str]) -> int:
    low = text.lower()
    return sum(1 for term in dict.fromkeys(terms) if _term_pattern(term).search(low))


def _term_pattern(term: str) -> re.Pattern[str]:
    # Treat a hyphenated query term as equivalent to spaces, but don't match
    # substrings (e.g. "rope" should not match "telescope").
    parts = [re.escape(part) for part in re.split(r"[\s-]+", term.strip()) if part]
    if not parts:
        return re.compile(r"(?!)")
    phrase = r"[\s-]+".join(parts)
    return re.compile(rf"(?<![a-z0-9]){phrase}(?![a-z0-9])", re.IGNORECASE)


def keywords(question: str) -> list[str]:
    stop = {
        "what", "which", "how", "does", "the", "and", "for", "with", "that", "this",
        "from", "into", "about", "being", "asked", "would", "could", "should", "there",
        "describe", "step", "reported", "known", "require", "requires", "implement",
        "implementation", "faithful", "failure", "modes", "limitations", "trade-offs",
        "tradeoffs", "benchmarks", "results", "method", "system", "paper", "core",
        "have", "been", "are", "was", "were", "investigate", "specifically",
        "published", "using", "used", "models", "model",
    }
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{3,}", question.lower())
    return [w for w in dict.fromkeys(words) if w not in stop][:8]


def is_relevant(text: str, terms: list[str], min_hits: int | None = None) -> bool:
    """Gate a source using exact-term overlap rather than substring matches."""
    if not terms:
        return True
    unique_terms = list(dict.fromkeys(terms))
    if min_hits is None:
        min_hits = min(len(unique_terms), max(2, (len(unique_terms) + 2) // 3))
    return relevance(text, unique_terms) >= min(min_hits, len(unique_terms))


def top_sentences(text: str, terms: list[str], limit: int) -> list[str]:
    unique: dict[str, str] = {}
    for sentence in sentences(text):
        unique.setdefault(sentence.casefold(), sentence)
    scored = sorted(
        unique.values(),
        key=lambda sentence: (-relevance(sentence, terms), len(sentence)),
    )
    return [sentence for sentence in scored if relevance(sentence, terms) > 0][:limit]


def json_get(
    url: str, headers: dict[str, str] | None = None, backoff_base: int = 2
) -> dict:
    return json.loads(
        http_get(url, headers=headers, backoff_base=backoff_base).decode("utf-8")
    )


def xml_get(url: str) -> ET.Element:
    return ET.fromstring(http_get(url))
