"""Core data records shared across the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Source:
    url: str
    title: str
    kind: str  # arxiv | wikipedia | web | semantic_scholar | github | pdf
    authors: list[str] = field(default_factory=list)
    year: str = ""
    snippet: str = ""
    pdf_url: str = ""


@dataclass
class Evidence:
    """A single grounded claim: the writer may only use these."""

    id: str
    claim: str
    quote: str
    source: Source
    retrieved_at: str = field(default_factory=now_iso)
    credibility: float = 0.5  # 0..1, set by the scout heuristic
    topic: str = ""
    page: int | None = None

    @staticmethod
    def make_id(url: str, quote: str) -> str:
        digest = hashlib.sha1(f"{url}\n{quote}".encode("utf-8")).hexdigest()
        return f"E{digest[:10]}"


@dataclass
class PaperDocument:
    """A paper's available full text, kept separate from extracted evidence."""

    id: str
    source: Source
    abstract: str
    full_text: str
    page_count: int
    text_status: str  # full_text | abstract_only
    parser_warnings: list[str] = field(default_factory=list)

    @property
    def pages(self) -> list[str]:
        return [
            part
            for part in self.full_text.split("\n\f\n")
            if part.strip()
        ]


@dataclass
class SubQuestion:
    id: str
    question: str
    rationale: str = ""


@dataclass
class ResearchPlan:
    instruction: str
    sub_questions: list[SubQuestion]
    success_criteria: list[str]


@dataclass
class Decision:
    """An implementation decision proposed from the evidence."""

    topic: str
    decision: str
    alternatives: list[str]
    rationale: str
    evidence_ids: list[str] = field(default_factory=list)
    id: str = ""


@dataclass
class HandoffItem:
    """A decision packaged for a human or an executing agent."""

    id: str
    topic: str
    action: str
    alternatives: list[str]
    rationale: str
    evidence: list[str]  # evidence IDs
    sources: list[str]  # URLs backing the evidence
    status: str = "proposed"  # proposed | approved | rejected | implemented
    note: str = ""
