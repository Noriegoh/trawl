"""Research planning: turn an instruction into scoped sub-questions."""

from __future__ import annotations

import json
import re

from .llm import LLMClient
from .records import ResearchPlan, SubQuestion

PLANNER_SYSTEM = """You are the planning stage of a rigorous research agent.
Given an instruction, produce research questions that would let a reader
actually implement or evaluate the thing being asked about.
Be specific and technical. Prefer 3-6 questions.
Return ONLY JSON:
{"sub_questions": [{"question": "...", "rationale": "..."}],
 "success_criteria": ["..."]}"""


def make_plan(instruction: str, llm: LLMClient) -> ResearchPlan:
    raw = llm.complete(PLANNER_SYSTEM, instruction, max_output_tokens=1200)
    parsed = _parse_json(raw)
    if not parsed:
        return _fallback_plan(instruction)

    questions = [
        SubQuestion(id=f"Q{i + 1}", question=q["question"].strip(), rationale=q.get("rationale", ""))
        for i, q in enumerate(parsed.get("sub_questions", []))
        if isinstance(q, dict) and q.get("question")
    ]
    if not questions:
        return _fallback_plan(instruction)
    return ResearchPlan(
        instruction=instruction,
        sub_questions=questions,
        success_criteria=[c for c in parsed.get("success_criteria", []) if isinstance(c, str)],
    )


def _fallback_plan(instruction: str) -> ResearchPlan:
    """Deterministic plan when the model output is unavailable or malformed."""
    return ResearchPlan(
        instruction=instruction,
        sub_questions=[
            SubQuestion("Q1", f"What is the core method being asked about? ({instruction[:120]})"),
            SubQuestion("Q2", "What algorithm or system does it describe, step by step?"),
            SubQuestion("Q3", "What are the reported results, benchmarks and trade-offs?"),
            SubQuestion("Q4", "What are the known failure modes and limitations?"),
            SubQuestion("Q5", "What would a faithful implementation require?"),
        ],
        success_criteria=["Every claim in the output cites evidence."],
    )


def _parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
