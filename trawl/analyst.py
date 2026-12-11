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
from .records import Decision, ResearchPlan

ANALYST_SYSTEM = """You are the analysis stage of a rigorous research agent.
You receive a research plan and an evidence store. Every evidence item has
an ID. Rules:
- Use ONLY the evidence provided. Never introduce outside claims.
- Cite evidence IDs inline like [E12ab34cd56].
- Prefer primary sources (papers, repos) over secondary ones.
- Surface contradictions instead of averaging them.
- If evidence is insufficient for a point, say "insufficient evidence".

Return JSON:
{"landscape": "prose overview of the research landscape",
 "algorithm": "the core method/algorithm described step by step, or 'insufficient evidence'",
 "results": "reported benchmarks, numbers and trade-offs",
 "limitations": "failure modes and open problems",
 "contradictions": ["..."],
 "decisions": [{"topic": "...", "decision": "...", "alternatives": ["..."],
                "rationale": "...", "evidence_ids": ["E..."]}],
 "gaps": ["what is still unknown"]}"""


def analyze(plan: ResearchPlan, store: EvidenceStore, llm: LLMClient) -> dict:
    user = (
        f"Instruction:\n{plan.instruction}\n\n"
        f"Sub-questions:\n{_questions(plan)}\n\n"
        f"Evidence store:\n{store.to_markdown()}"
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
            "decisions": [],
            "gaps": [],
        }
    parsed.setdefault("decisions", [])
    return parsed


def decisions_from(analysis: dict) -> list[Decision]:
    out: list[Decision] = []
    for d in analysis.get("decisions", []):
        if not isinstance(d, dict) or not d.get("decision"):
            continue
        out.append(
            Decision(
                topic=d.get("topic", "general"),
                decision=d["decision"],
                alternatives=[a for a in d.get("alternatives", []) if isinstance(a, str)],
                rationale=d.get("rationale", ""),
                evidence_ids=[e for e in d.get("evidence_ids", []) if isinstance(e, str)],
            )
        )
    return out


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
