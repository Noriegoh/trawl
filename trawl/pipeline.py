"""Pipeline orchestration: plan -> scout -> analyze -> verify -> write."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .analyst import analyze, decisions_from
from .evidence import EvidenceStore
from .llm import LLMClient, get_client
from .planner import make_plan
from .records import Decision, ResearchPlan
from .scouting import ScoutReport, run_scouts
from .verifier import uncited_claims, verify_text
from .writer import write_brief, write_paper


@dataclass
class RunConfig:
    output_dir: Path
    sources: list[str] | None = None
    pdf_paths: list[Path] = field(default_factory=list)
    max_per_source: int = 3
    model: str | None = None


@dataclass
class RunResult:
    plan: ResearchPlan
    scout: ScoutReport
    analysis: dict
    decisions: list[Decision]
    paper: str
    brief: str
    problems: list[str]


def run(instruction: str, config: RunConfig, llm: LLMClient | None = None) -> RunResult:
    llm = llm or get_client(config.model)
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)

    plan = make_plan(instruction, llm)
    (out / "plan.json").write_text(
        _plan_json(plan), encoding="utf-8"
    )

    scout = run_scouts(
        plan,
        enabled=config.sources,
        pdf_paths=config.pdf_paths,
        max_per_source=config.max_per_source,
    )
    scout.store.save(out)

    analysis = analyze(plan, scout.store, llm)
    decisions = decisions_from(analysis)

    paper, paper_problems = verify_text(write_paper(plan, analysis, scout.store, llm), scout.store)
    brief, brief_problems = verify_text(
        write_brief(plan, analysis, decisions, scout.store, llm), scout.store
    )

    (out / "paper.md").write_text(paper, encoding="utf-8")
    (out / "brief.md").write_text(brief, encoding="utf-8")
    (out / "analysis.md").write_text(_analysis_md(analysis), encoding="utf-8")

    problems = paper_problems + brief_problems
    uncited = uncited_claims(paper) + uncited_claims(brief)
    if uncited:
        problems.append(f"{uncited} uncited claim sentence(s) flagged")

    (out / "report.md").write_text(
        _report(instruction, plan, scout, len(scout.store), decisions, problems),
        encoding="utf-8",
    )

    return RunResult(
        plan=plan,
        scout=scout,
        analysis=analysis,
        decisions=decisions,
        paper=paper,
        brief=brief,
        problems=problems,
    )


def _plan_json(plan: ResearchPlan) -> str:
    import json

    return json.dumps(
        {
            "instruction": plan.instruction,
            "sub_questions": [
                {"id": q.id, "question": q.question, "rationale": q.rationale}
                for q in plan.sub_questions
            ],
            "success_criteria": plan.success_criteria,
        },
        indent=2,
    )


def _analysis_md(analysis: dict) -> str:
    lines = ["# Analysis", ""]
    for key, value in analysis.items():
        lines.append(f"## {key}")
        if isinstance(value, list):
            lines += [f"- {v}" for v in value]
        elif isinstance(value, dict):
            lines.append(f"```json\n{value}\n```")
        else:
            lines.append(str(value))
        lines.append("")
    return "\n".join(lines)


def _report(
    instruction: str,
    plan: ResearchPlan,
    scout: ScoutReport,
    total: int,
    decisions: list[Decision],
    problems: list[str],
) -> str:
    lines = [
        "# trawl run report",
        "",
        f"**Instruction:** {instruction}",
        "",
        f"- Sub-questions: {len(plan.sub_questions)}",
        f"- Unique evidence: {total} (from {scout.store.source_count()} sources)",
        f"- Proposed decisions: {len(decisions)}",
        "",
        "## Evidence per scout",
    ]
    lines += [f"- {name}: {count}" for name, count in sorted(scout.per_source.items())]
    lines += ["", "## Scout errors"]
    lines += [f"- {e}" for e in scout.errors] or ["- none"]
    lines += ["", "## Verification"]
    lines += [f"- {p}" for p in problems] or ["- all citations resolved"]
    return "\n".join(lines)
