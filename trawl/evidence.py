"""Evidence store: dedupe, credibility, contradiction hints, serialization."""

from __future__ import annotations

import json
from pathlib import Path

from .records import Evidence

# Higher is more trustworthy for algorithm-level claims.
KIND_CREDIBILITY = {
    "arxiv": 0.9,
    "semantic_scholar": 0.85,
    "pdf": 0.8,
    "github": 0.75,
    "wikipedia": 0.6,
    "web": 0.5,
}


class EvidenceStore:
    def __init__(
        self,
        items: list[Evidence] | None = None,
        max_sources: int = 0,
        allowed_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> None:
        self._items: dict[str, Evidence] = {}
        self.max_sources = max_sources
        self.allowed_domains = allowed_domains or []
        self.exclude_domains = exclude_domains or []
        for item in items or []:
            self.add(item)

    def add(self, evidence: Evidence) -> bool:
        """Add an evidence record. Returns False when it is a duplicate,
        excluded by domain policy, or over the source budget."""
        url = evidence.source.url
        is_local_file = url.startswith("file://")
        if not is_local_file and self.exclude_domains and _host_matches(url, self.exclude_domains):
            return False
        if not is_local_file and self.allowed_domains and not _host_matches(url, self.allowed_domains):
            return False
        key = Evidence.make_id(url, evidence.quote)
        if key in self._items:
            return False
        if (
            self.max_sources
            and url not in {e.source.url for e in self._items.values()}
            and self.source_count() >= self.max_sources
        ):
            return False
        evidence.id = key
        self._items[key] = evidence
        return True

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items.values())

    def get(self, evidence_id: str) -> Evidence | None:
        return self._items.get(evidence_id)

    def by_topic(self) -> dict[str, list[Evidence]]:
        grouped: dict[str, list[Evidence]] = {}
        for item in self._items.values():
            grouped.setdefault(item.topic or "general", []).append(item)
        return grouped

    def source_count(self) -> int:
        return len({item.source.url for item in self._items.values()})

    def contradictions(self) -> list[tuple[Evidence, Evidence]]:
        """Cheap heuristic: same topic, opposing negation markers.

        Real contradiction detection is a model task; this only flags
        candidates so the analyst can look at them.
        """
        pairs: list[tuple[Evidence, Evidence]] = []
        items = list(self._items.values())
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if a.topic != b.topic or a.source.url == b.source.url:
                    continue
                if _opposed(a.claim, b.claim):
                    pairs.append((a, b))
        return pairs

    def to_markdown(self) -> str:
        lines = ["# Evidence store", ""]
        for topic, items in sorted(self.by_topic().items()):
            lines += [f"## {topic}", ""]
            for e in items:
                lines.extend([
                    f"- **{e.id}** ({e.source.kind}, credibility {e.credibility:.2f}) "
                    f"{e.claim}",
                    f"  > {e.quote}",
                ])
                if e.page is not None:
                    lines.append(f"  > - page {e.page}")
                lines.append(f"  > - {e.source.title} - {e.source.url}")
            lines.append("")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            [
                {
                    "id": e.id,
                    "claim": e.claim,
                    "quote": e.quote,
                    "topic": e.topic,
                    "credibility": e.credibility,
                    "retrieved_at": e.retrieved_at,
                    "source": {
                        "url": e.source.url,
                        "title": e.source.title,
                        "kind": e.source.kind,
                        "authors": e.source.authors,
                        "year": e.source.year,
                        "pdf_url": e.source.pdf_url,
                    },
                    "page": e.page,
                }
                for e in self._items.values()
            ],
            indent=2,
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "evidence.json").write_text(self.to_json(), encoding="utf-8")
        (directory / "evidence.md").write_text(self.to_markdown(), encoding="utf-8")


_NEGATIONS = ("no ", "not ", "never", "fails", "worse", "doesn't", "cannot")


def _host_matches(url: str, domains: list[str]) -> bool:
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    return any(host == d.lower() or host.endswith("." + d.lower()) for d in domains)


def _opposed(a: str, b: str) -> bool:
    a_low, b_low = a.lower(), b.lower()
    a_neg = any(m in a_low for m in _NEGATIONS)
    b_neg = any(m in b_low for m in _NEGATIONS)
    if a_neg == b_neg:
        return False
    words_a = {w for w in a_low.split() if len(w) > 4}
    words_b = {w for w in b_low.split() if len(w) > 4}
    return len(words_a & words_b) >= 3
