"""Analyst stage: long-context synthesis over the evidence store.

This is where the SubQ Savant long context earns its keep: the whole
evidence store is handed over at once so the model can map the research
landscape, reconcile contradictions, and extract the actual algorithm.
"""

from __future__ import annotations

import json
import re

from .evidence import EvidenceStore
from .llm import LLMClient
from .records import Decision, PaperDocument, ResearchPlan, SubQuestion

ANALYST_SYSTEM = """You are the analysis stage of a rigorous research agent.
You receive a research plan and an evidence store. Every evidence item has
an ID. Rules:
- Use ONLY the evidence provided. Never introduce outside claims.
- Cite evidence IDs inline like [E12ab34cd56].
- Prefer primary sources (papers, repos) over secondary ones.
- Surface contradictions instead of averaging them.
- If evidence is insufficient for a point, say "insufficient evidence".
- Analyze full-text papers comparatively; do not merely restate abstracts.
- Separate what the papers report from your own cross-paper interpretation.
- Distinguish comparable results from results with incompatible setups.
- Cite the page-grounded evidence IDs supplied with the papers.

Return JSON:
{"landscape": "prose overview of the research landscape",
 "algorithm": "the core method/algorithm described step by step, or 'insufficient evidence'",
 "results": "reported benchmarks, numbers and trade-offs",
 "limitations": "failure modes and open problems",
 "contradictions": ["..."],
 "paper_analyses": [{"paper_id": "P...", "title": "...", "research_question": "...",
   "method": "...", "assumptions": ["..."], "algorithm_steps": ["..."],
   "experimental_setup": "...", "reported_results": "...",
   "limitations": ["..."], "evidence_ids": ["E..."]}],
 "comparisons": [{"dimension": "...", "analysis": "...", "evidence_ids": ["E..."]}],
 "agreements": ["..."], "disagreements": ["..."],
 "non_comparable_results": ["..."], "implementation_implications": ["..."],
 "decisions": [{"topic": "...", "decision": "...", "alternatives": ["..."],
                "rationale": "...", "evidence_ids": ["E..."]}],
 "gaps": ["what is still unknown"]}"""


def analyze(
    plan: ResearchPlan,
    store: EvidenceStore,
    llm: LLMClient,
    papers: list[PaperDocument] | None = None,
) -> dict:
    user = (
        f"Instruction:\n{plan.instruction}\n\n"
        f"Sub-questions:\n{_questions(plan)}\n\n"
        f"Evidence store:\n{store.to_markdown()}\n\n"
        f"Paper corpus:\n{_papers_text(papers or [])}"
    )
    raw = llm.complete(ANALYST_SYSTEM, user, max_tokens=6000)
    parsed = _parse_json(raw)
    if parsed is None:
        return {
            "landscape": raw,
            "algorithm": "insufficient evidence",
            "results": "",
            "limitations": "",
            "contradictions": [],
            "paper_analyses": [],
            "comparisons": [],
            "agreements": [],
            "disagreements": [],
            "non_comparable_results": [],
            "implementation_implications": [],
            "decisions": [],
            "gaps": [],
        }
    parsed.setdefault("decisions", [])
    return parsed


def _papers_text(papers: list[PaperDocument]) -> str:
    if not papers:
        return "_No paper records were available._"
    parts: list[str] = []
    for paper in papers:
        text = paper.full_text or paper.abstract or "No text could be extracted."
        parts.append(
            f"### {paper.id}: {paper.source.title}\n"
            f"Text status: {paper.text_status}; pages: {paper.page_count}\n"
            f"Source: {paper.source.url}\n"
            f"Analyze only the available text below; do not infer missing sections.\n\n"
            f"{text}"
        )
    return "\n\n---\n\n".join(parts)


def decisions_from(analysis: dict) -> list[Decision]:
    out: list[Decision] = []
    for d in analysis.get("decisions", []):
        if not isinstance(d, dict) or not d.get("decision"):
            continue
        out.append(
            Decision(
                id=f"D{len(out) + 1}",
                topic=d.get("topic", "general"),
                decision=d["decision"],
                alternatives=[a for a in d.get("alternatives", []) if isinstance(a, str)],
                rationale=d.get("rationale", ""),
                evidence_ids=[e for e in d.get("evidence_ids", []) if isinstance(e, str)],
            )
        )
    return out


FOLLOW_UP_SYSTEM = """You are the planning stage of a research agent running a follow-up round.
You receive the instruction, the questions already asked, the current analysis
(gaps, contradictions) and the evidence topics with their counts.
Write up to {n} NEW research questions that would close the gaps or resolve
contradictions. Do not repeat existing questions. Be specific and searchable.
Return ONLY JSON: {{"sub_questions": [{{"question": "...", "rationale": "..."}}]}}"""


def follow_up_questions(
    plan: ResearchPlan,
    analysis: dict,
    store: EvidenceStore,
    llm: LLMClient,
    start_index: int,
    limit: int = 3,
) -> list[SubQuestion]:
    """Generate targeted questions for the next research round."""
    topics = {t: len(items) for t, items in store.by_topic().items()}
    user = (
        f"Instruction:\n{plan.instruction}\n\n"
        "Already asked:\n"
        + "\n".join(f"- {q.question}" for q in plan.sub_questions)
        + f"\n\nGaps:\n{_bullets(analysis.get('gaps'))}"
        + f"\n\nContradictions:\n{_bullets(analysis.get('contradictions'))}"
        + "\n\nEvidence topics (count):\n"
        + "\n".join(f"- {t}: {c}" for t, c in topics.items())
    )
    raw = llm.complete(FOLLOW_UP_SYSTEM.format(n=limit), user, max_tokens=800)
    parsed = _parse_json(raw) or {}
    candidates = [
        (q["question"].strip(), q.get("rationale", ""))
        for q in parsed.get("sub_questions", [])
        if isinstance(q, dict) and q.get("question")
    ]
    if not candidates:
        candidates = _fallback_follow_ups(analysis, topics, plan, limit)

    seen = {q.question.lower() for q in plan.sub_questions}
    out: list[SubQuestion] = []
    for question, rationale in candidates:
        if question.lower() in seen:
            continue
        seen.add(question.lower())
        out.append(SubQuestion(f"Q{start_index + len(out)}", question, rationale))
        if len(out) >= limit:
            break
    return out


def _fallback_follow_ups(
    analysis: dict, topics: dict[str, int], plan: ResearchPlan, limit: int
) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    for gap in analysis.get("gaps") or []:
        if isinstance(gap, str) and gap.strip():
            candidates.append((f"Investigate: {gap.strip()}", "open gap"))
    for contradiction in analysis.get("contradictions") or []:
        if isinstance(contradiction, str) and contradiction.strip():
            candidates.append((f"Resolve contradiction: {contradiction.strip()}", "conflicting evidence"))
    for topic, count in sorted(topics.items(), key=lambda kv: kv[1]):
        if count <= 1:
            candidates.append((f"{topic} in depth", f"only {count} evidence item(s)"))
    if not candidates:
        candidates.append((f"{plan.instruction} - deeper technical details", "no gaps detected"))
    return candidates[:limit]


def _bullets(value) -> str:
    if not value:
        return "- none"
    if isinstance(value, list):
        return "\n".join(f"- {v}" for v in value)
    return f"- {value}"


def _questions(plan: ResearchPlan) -> str:
    return "\n".join(f"- {sq.id}: {sq.question}" for sq in plan.sub_questions)


def _parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
