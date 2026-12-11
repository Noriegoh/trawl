"""Writer stage: produce the paper and the implementation brief.

The writer only sees the verified analysis plus the evidence store, and
is instructed to cite evidence IDs for every claim.
"""

from __future__ import annotations

from .evidence import EvidenceStore
from .llm import LLMClient
from .records import Decision, ResearchPlan

PAPER_SYSTEM = """You are the writing stage of a rigorous research agent.
Write a concise, technical research paper in Markdown from the analysis
provided. Rules:
- Every substantive claim MUST cite an evidence ID like [E12ab34cd56].
- Never invent citations, numbers, or claims not in the analysis.
- Clearly mark open questions as "Open question".
Sections: Title, Abstract, 1 Introduction, 2 Method, 3 Findings,
4 Limitations & Contradictions, 5 Open Questions, References."""

BRIEF_SYSTEM = """You are writing an implementation brief for an engineer
(or an AI coding agent) who must act on the research. Rules:
- Every recommendation must cite evidence IDs like [E12ab34cd56].
- Be concrete: data structures, complexity, parameters, pitfalls.
Sections: Goal, Algorithm summary, Decisions (with alternatives and why),
Implementation steps, Parameters, Pitfalls, Validation plan."""


def write_paper(
    plan: ResearchPlan,
    analysis: dict,
    store: EvidenceStore,
    llm: LLMClient,
    audience: str = "engineer",
    max_pages: int = 6,
) -> str:
    user = (
        f"Instruction:\n{plan.instruction}\n\n"
        f"Audience: {audience}\n"
        f"Length: at most {max_pages} pages of Markdown.\n\n"
        f"Analysis:\n{_analysis_md(analysis)}\n\n"
        f"Evidence:\n{store.to_markdown()}"
    )
    return llm.complete(PAPER_SYSTEM, user, max_tokens=8000)


def write_brief(
    plan: ResearchPlan,
    analysis: dict,
    decisions: list[Decision],
    store: EvidenceStore,
    llm: LLMClient,
) -> str:
    user = (
        f"Instruction:\n{plan.instruction}\n\n"
        f"Analysis:\n{_analysis_md(analysis)}\n\n"
        f"Proposed decisions:\n{_decisions_md(decisions)}\n\n"
        f"Evidence:\n{store.to_markdown()}"
    )
    return llm.complete(BRIEF_SYSTEM, user, max_tokens=5000)


def _analysis_md(analysis: dict) -> str:
    keys = ("landscape", "algorithm", "results", "limitations", "gaps")
    parts = []
    for key in keys:
        value = analysis.get(key)
        if value:
            parts.append(f"## {key}\n{value if isinstance(value, str) else _join(value)}")
    contradictions = analysis.get("contradictions") or []
    if contradictions:
        parts.append(f"## contradictions\n{_join(contradictions)}")
    return "\n\n".join(parts)


def _decisions_md(decisions: list[Decision]) -> str:
    lines = []
    for d in decisions:
        cites = " ".join(f"[{e}]" for e in d.evidence_ids)
        lines.append(f"- {d.topic}: {d.decision} {cites}".rstrip())
        if d.alternatives:
            lines.append(f"  alternatives: {', '.join(d.alternatives)}")
        if d.rationale:
            lines.append(f"  rationale: {d.rationale}")
    return "\n".join(lines)


def _join(value) -> str:
    if isinstance(value, list):
        return "\n".join(f"- {v}" for v in value)
    return str(value)
