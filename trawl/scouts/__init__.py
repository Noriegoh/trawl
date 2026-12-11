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


def http_get(url: str, timeout: int = 20, ua: str = USER_AGENT) -> bytes:
    """GET with retry/backoff for rate limits (429) and transient 5xx."""
    req = urllib.request.Request(url, headers={"User-Agent": ua})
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
        time.sleep(2 ** attempt)
    assert last is not None
    raise last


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


def json_get(url: str) -> dict:
    return json.loads(http_get(url).decode("utf-8"))


def xml_get(url: str) -> ET.Element:
    return ET.fromstring(http_get(url))
