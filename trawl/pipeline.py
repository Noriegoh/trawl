"""Pipeline orchestration: plan -> scout -> analyze -> verify -> write."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .analyst import analyze, decisions_from, follow_up_questions
from .evidence import EvidenceStore
from .handoff import build_handoff, save as save_handoff
from .llm import LLMClient, get_client
from .papers import collect_papers, save_corpus
from .planner import make_plan
from .records import Decision, PaperDocument, ResearchPlan, SubQuestion
from .scouting import ScoutReport, run_scouts
from .verifier import citation_support_issues, uncited_claims, verify_text
from .writer import write_brief, write_paper


@dataclass
class RunConfig:
    output_dir: Path
    sources: list[str] | None = None
    pdf_paths: list[Path] = field(default_factory=list)
    max_per_source: int = 3
    model: str | None = None
    depth: int = 1  # 1 = single pass; >1 adds follow-up rounds driven by gaps
    handoff: bool = True  # write handoff.json / handoff.md
    max_sources: int = 0  # 0 = unlimited
    recency_years: int = 0  # 0 = any year
    allowed_domains: list[str] = field(default_factory=list)
    exclude_domains: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)
    audience: str = "engineer"
    max_pages: int = 6
    max_papers: int = 8
    preset_plan: list[SubQuestion] = field(default_factory=list)  # skip the planner
    backend: str = "auto"


@dataclass
class RunResult:
    plan: ResearchPlan
    scout: ScoutReport
    analysis: dict
    decisions: list[Decision]
    paper: str
    brief: str
    problems: list[str]
    rounds: int = 1
    follow_ups: list[str] = field(default_factory=list)
    handoff_path: Path | None = None
    papers: list[PaperDocument] = field(default_factory=list)


def run(instruction: str, config: RunConfig, llm: LLMClient | None = None) -> RunResult:
    llm = llm or get_client(config.model, config.backend)
    out = config.output_dir

    plan = (
        ResearchPlan(instruction, list(config.preset_plan), ["Every claim in the output cites evidence."])
        if config.preset_plan
        else make_plan(instruction, llm)
    )
    scout = run_scouts(
        plan,
        enabled=config.sources,
        max_per_source=config.max_per_source,
        max_sources=config.max_sources,
        recency_years=config.recency_years,
        allowed_domains=config.allowed_domains,
        exclude_domains=config.exclude_domains,
        must_include=config.must_include,
    )
    paper_query = _paper_query(instruction, plan)
    evidence_before_papers = len(scout.store)
    papers, paper_errors = collect_papers(
        scout.store, config.pdf_paths, paper_query, config.max_papers
    )
    paper_evidence_count = len(scout.store) - evidence_before_papers
    if paper_evidence_count:
        scout.per_source["full_text"] = paper_evidence_count
    scout.papers = papers
    scout.errors.extend(paper_errors)
    analysis, analysis_problems = _ground_analysis(
        analyze(plan, scout.store, llm, papers), scout.store
    )

    follow_ups: list[str] = []
    rounds = 1
    while rounds < config.depth and _has_leads(analysis):
        new_questions = follow_up_questions(
            plan, analysis, scout.store, llm,
            start_index=len(plan.sub_questions) + 1,
        )
        if not new_questions:
            break
        plan.sub_questions.extend(new_questions)
        follow_ups.extend(q.question for q in new_questions)
        deeper = run_scouts(
            ResearchPlan(instruction, new_questions, plan.success_criteria),
            enabled=config.sources,
            max_per_source=config.max_per_source,
            max_sources=config.max_sources,
            recency_years=config.recency_years,
            allowed_domains=config.allowed_domains,
            exclude_domains=config.exclude_domains,
            must_include=config.must_include,
        )
        for evidence in deeper.store:
            scout.store.add(evidence)
        scout.errors.extend(deeper.errors)
        for name, count in deeper.per_source.items():
            scout.per_source[name] = scout.per_source.get(name, 0) + count
        evidence_before_papers = len(scout.store)
        papers, paper_errors = collect_papers(
            scout.store,
            config.pdf_paths,
            _paper_query(instruction, plan),
            config.max_papers,
            existing=papers,
        )
        paper_evidence_count = len(scout.store) - evidence_before_papers
        if paper_evidence_count:
            scout.per_source["full_text"] = (
                scout.per_source.get("full_text", 0) + paper_evidence_count
            )
        scout.papers = papers
        scout.errors.extend(paper_errors)
        rounds += 1
        analysis, round_problems = _ground_analysis(
            analyze(plan, scout.store, llm, papers), scout.store
        )
        analysis_problems.extend(round_problems)

    out.mkdir(parents=True, exist_ok=True)
    scout.store.save(out)
    save_corpus(out, papers)
    (out / "plan.json").write_text(_plan_json(plan), encoding="utf-8")

    decisions = decisions_from(analysis)

    paper, paper_problems = verify_text(
        write_paper(
            plan, analysis, scout.store, llm,
            audience=config.audience, max_pages=config.max_pages,
        ),
        scout.store,
    )
    brief, brief_problems = verify_text(
        write_brief(plan, analysis, decisions, scout.store, llm), scout.store
    )

    (out / "paper.md").write_text(paper, encoding="utf-8")
    (out / "brief.md").write_text(brief, encoding="utf-8")
    (out / "analysis.md").write_text(_analysis_md(analysis), encoding="utf-8")
    import json

    (out / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    handoff_path = None
    if config.handoff:
        handoff_path = out / "handoff.json"
        save_handoff(handoff_path, instruction, build_handoff(instruction, decisions, scout.store))

    problems = analysis_problems + paper_problems + brief_problems
    problems.extend(citation_support_issues(paper, scout.store))
    problems.extend(citation_support_issues(brief, scout.store))
    uncited = uncited_claims(paper) + uncited_claims(brief)
    if uncited:
        problems.append(f"{uncited} uncited claim sentence(s) flagged")

    (out / "report.md").write_text(
        _report(instruction, plan, scout, len(scout.store), decisions, problems, rounds, follow_ups),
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
        rounds=rounds,
        follow_ups=follow_ups,
        handoff_path=handoff_path,
        papers=papers,
    )


def _has_leads(analysis: dict) -> bool:
    return bool(analysis.get("gaps") or analysis.get("contradictions"))


def _ground_analysis(analysis: dict, store: EvidenceStore) -> tuple[dict, list[str]]:
    import json

    raw = json.dumps(analysis)
    verified, problems = verify_text(raw, store)
    return json.loads(verified), problems


def _paper_query(instruction: str, plan: ResearchPlan) -> str:
    return "\n".join([instruction, *(question.question for question in plan.sub_questions)])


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
    import json

    lines = ["# Analysis", ""]
    for key, value in analysis.items():
        lines.append(f"## {key}")
        if isinstance(value, list):
            if any(not isinstance(item, str) for item in value):
                lines.append(f"```json\n{json.dumps(value, indent=2)}\n```")
            else:
                lines += [f"- {v}" for v in value]
        elif isinstance(value, dict):
            lines.append(f"```json\n{json.dumps(value, indent=2)}\n```")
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
    rounds: int = 1,
    follow_ups: list[str] | None = None,
) -> str:
    lines = [
        "# trawl run report",
        "",
        f"**Instruction:** {instruction}",
        "",
        f"- Research rounds: {rounds}",
        f"- Sub-questions: {len(plan.sub_questions)}",
        f"- Unique evidence: {total} (from {scout.store.source_count()} sources)",
        f"- Papers analyzed: {len(scout.papers)} "
        f"({sum(p.text_status == 'full_text' for p in scout.papers)} full text, "
        f"{sum(p.text_status == 'truncated' for p in scout.papers)} truncated, "
        f"{sum(p.text_status == 'abstract_only' for p in scout.papers)} abstract only)",
        f"- Proposed decisions: {len(decisions)}",
        "",
        "## Evidence per scout",
    ]
    lines += [f"- {name}: {count}" for name, count in sorted(scout.per_source.items())]
    if follow_ups:
        lines += ["", "## Follow-up questions"]
        lines += [f"- {q}" for q in follow_ups]
    lines += ["", "## Scout errors"]
    lines += [f"- {e}" for e in scout.errors] or ["- none"]
    lines += ["", "## Citation and grounding checks"]
    lines += [f"- {p}" for p in problems] or [
        "- no unknown citations, uncited long claims, or weak-overlap warnings detected"
    ]
    return "\n".join(lines)
