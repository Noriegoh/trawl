"""Writer stage: produce the paper and the implementation brief.

The writer only sees the verified analysis plus the evidence store, and
is instructed to cite evidence IDs for every claim.
"""

from __future__ import annotations

import json

from .evidence import EvidenceStore
from .llm import LLMClient, LLMError
from .records import Decision, ResearchPlan

PAPER_SYSTEM = """You are the writing stage of a rigorous research agent.
Write a technical comparative research report from the analysis provided.
The goal is deep cross-paper analysis that helps an engineer or researcher
make decisions, not a paper-by-paper abstract summary. Rules:
- Every substantive claim MUST cite an evidence ID like [E12ab34cd56].
- Never invent citations, numbers, or claims not in the analysis.
- Use the structured research proposal in the analysis as the source of the
  proposed algorithm/system; do not invent a different design while writing.
- Keep reported paper results separate from the proposed cross-paper synthesis.
- Distinguish each paper's reported results from cross-paper interpretation.
- Explain methods, assumptions, experimental setups, and where comparisons
  are not valid because the setups differ.
- Surface disagreements and gaps explicitly; do not force a consensus.
- Clearly mark open questions as "Open question".
Sections: Title, Executive summary, Research question, Paper-by-paper
technical analysis, Comparative method analysis, Proposed integrated
algorithm/system (including component provenance and integration risks),
Experiment plan (baselines, ablations, metrics, milestones, acceptance
criteria), Proposal critique, Results and comparability, Agreements and
disagreements, Implementation implications, Limitations and evidence gaps,
Open questions, References."""

BRIEF_SYSTEM = """You are writing an implementation brief for an engineer
(or an AI coding agent) who must act on the research. Rules:
- Every recommendation must cite evidence IDs like [E12ab34cd56].
- Be concrete: data structures, complexity, parameters, pitfalls.
- Base the algorithm summary and implementation steps on the structured
  research proposal in the analysis. Distinguish evidence-backed choices from
  hypotheses and do not invent source support.
Sections: Goal, Proposed system, Algorithm summary, Component provenance,
Decisions (with alternatives and why), Implementation steps, Parameters,
Integration risks, Experiment milestones, Acceptance criteria, Open questions."""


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
    return _complete_nonempty(llm, PAPER_SYSTEM, user, 8000, "research report")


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
    return _complete_nonempty(llm, BRIEF_SYSTEM, user, 5000, "implementation brief")


def _complete_nonempty(
    llm: LLMClient,
    system: str,
    user: str,
    max_output_tokens: int,
    deliverable: str,
) -> str:
    """Retry an empty completion once, then fail instead of saving an empty file."""
    text = llm.complete(system, user, max_output_tokens=max_output_tokens)
    if text.strip():
        return text
    retry_user = (
        f"{user}\n\n"
        f"Your previous response was empty. Return the complete Markdown "
        f"{deliverable} now, following every rule above."
    )
    text = llm.complete(system, retry_user, max_output_tokens=max_output_tokens)
    if not text.strip():
        raise LLMError(
            f"The model returned an empty {deliverable} twice; no output was saved. "
            "Check the endpoint's output limit and model response."
        )
    return text


def _analysis_md(analysis: dict) -> str:
    keys = (
        "landscape",
        "paper_analyses",
        "comparisons",
        "research_proposal",
        "agreements",
        "disagreements",
        "non_comparable_results",
        "implementation_implications",
        "algorithm",
        "results",
        "limitations",
        "gaps",
    )
    parts = []
    for key in keys:
        value = analysis.get(key)
        if value:
            if isinstance(value, (dict, list)) and (
                isinstance(value, dict) or any(not isinstance(item, str) for item in value)
            ):
                rendered = f"```json\n{json.dumps(value, indent=2)}\n```"
            else:
                rendered = value if isinstance(value, str) else _join(value)
            parts.append(f"## {key}\n{rendered}")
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
        return "\n".join(
            f"- {item}" if isinstance(item, str) else f"- {item}"
            for item in value
        )
    return str(value)
