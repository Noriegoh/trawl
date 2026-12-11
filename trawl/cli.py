"""trawl command line interface."""

from __future__ import annotations

from pathlib import Path

import click

from . import __version__
from . import handoff as handoff_mod
from .analyst import AnalysisResponseError
from .llm import LLMError, get_client
from .pipeline import RunConfig, run
from .planner import make_plan
from .records import SubQuestion, now_iso
from .settings import PRESETS, describe, load_settings, task_instruction, task_plan, write_example


@click.group()
@click.version_option(__version__)
def main() -> None:
    """trawl - grounded AI research: scout, analyze, and write without slop."""


@main.command()
@click.argument("instruction", required=False)
@click.option("-o", "--output", "output", type=click.Path(path_type=Path), default=None,
              help="Output directory (default: runs/<timestamp>).")
@click.option("-s", "--source", "sources", multiple=True,
              type=click.Choice(["arxiv", "wikipedia", "semantic_scholar", "github", "web"]),
              help="Scout to enable (repeatable; overrides config).")
@click.option("--pdf", "pdfs", multiple=True, type=click.Path(exists=True, path_type=Path),
              help="Local PDF to ingest (repeatable).")
@click.option("-n", "--max-per-source", type=int, default=None,
              help="Max evidence items per source per question.")
@click.option("-m", "--model", default=None, help="Model name for the LLM backend.")
@click.option("-d", "--depth", type=click.IntRange(1, 5), default=None,
              help="Research rounds; >1 digs into gaps and contradictions.")
@click.option("--no-handoff", is_flag=True, help="Skip writing handoff.json / handoff.md.")
@click.option("--handoff/--handoff-off", "handoff_flag", default=None,
              help="Force handoff output on/off, overriding config.")
@click.option("--preset", type=click.Choice(sorted(PRESETS)), default=None,
              help="quick | survey | deep - bundles depth, budgets and page limits.")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Explicit TOML config file (overrides trawl.toml).")
@click.option("--task", "task_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Agent task file (.json/.toml): {instruction, config, plan}.")
@click.option("--dry-run", is_flag=True, help="Show the resolved config and planned questions; no network.")
@click.option("--review", is_flag=True, help="Edit the plan interactively before running.")
@click.option("--recency-years", type=int, default=None, help="Only sources from the last N years.")
@click.option("--max-sources", type=int, default=None, help="Hard cap on unique sources (0 = unlimited).")
@click.option("--audience", default=None, help="Reader of the paper (engineer, researcher, executive).")
@click.option("--max-pages", type=int, default=None, help="Max pages of the generated paper.")
@click.option("--max-papers", type=int, default=None,
              help="Max full-text papers to include in the analysis context.")
@click.option("--backend", type=click.Choice(["auto", "subq", "openai"]), default=None,
              help="LLM backend (secrets come from env vars only).")
def research(instruction: str | None, output: Path | None, sources: tuple[str, ...],
             pdfs: tuple[Path, ...], max_per_source: int | None, model: str | None,
             depth: int | None, no_handoff: bool, handoff_flag: bool | None,
             preset: str | None, config_path: Path | None, task_file: Path | None,
             dry_run: bool, review: bool, recency_years: int | None, max_sources: int | None,
             audience: str | None, max_pages: int | None, max_papers: int | None,
             backend: str | None) -> None:
    """Run the full pipeline on INSTRUCTION (or the instruction in --task)."""
    if task_file and not instruction:
        instruction = task_instruction(task_file)
    if not instruction:
        raise click.UsageError("INSTRUCTION is required (or provide --task with an instruction)")

    cli_layer = {
        "sources": list(sources) or None,
        "max_per_source": max_per_source,
        "model": model,
        "depth": depth,
        "handoff": False if no_handoff else handoff_flag,
        "recency_years": recency_years,
        "max_sources": max_sources,
        "audience": audience,
        "max_pages": max_pages,
        "max_papers": max_papers,
        "backend": backend,
        "output": str(output) if output else None,
    }
    try:
        settings = load_settings(
            cli=cli_layer, config_path=config_path, preset=preset, task_file=task_file
        )
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc

    preset_plan = [
        SubQuestion(q.get("id", f"Q{i + 1}"), q["question"], q.get("rationale", ""))
        for i, q in enumerate(task_plan(task_file) if task_file else [])
        if isinstance(q, dict) and q.get("question")
    ]

    if dry_run or review:
        _show_plan(instruction, settings, preset_plan)
        if dry_run:
            return
        plan = _review_plan(instruction, preset_plan, settings)
        if plan is None:
            raise click.Abort()
        preset_plan = plan

    out = Path(settings.output) if settings.output else (
        Path("runs") / now_iso().replace(":", "").replace("-", "")
    )
    config = RunConfig(
        output_dir=out,
        sources=settings.sources,
        pdf_paths=list(pdfs),
        max_per_source=settings.max_per_source,
        model=settings.model or None,
        depth=settings.depth,
        handoff=settings.handoff,
        max_sources=settings.max_sources,
        recency_years=settings.recency_years,
        allowed_domains=settings.allowed_domains,
        exclude_domains=settings.exclude_domains,
        must_include=settings.must_include,
        audience=settings.audience,
        max_pages=settings.max_pages,
        max_papers=settings.max_papers,
        preset_plan=preset_plan,
        backend=settings.backend,
    )
    try:
        llm = get_client(config.model, config.backend)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"output        : {out}")
    try:
        result = run(instruction, config, llm=llm)
    except (LLMError, AnalysisResponseError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"rounds        : {result.rounds}")
    if result.follow_ups:
        click.echo(f"follow-ups    : {len(result.follow_ups)} questions")
    click.echo(
        f"evidence      : {len(result.scout.store)} items from "
        f"{result.scout.store.source_count()} sources"
    )
    if result.scout.errors:
        click.echo(f"scout errors  : {len(result.scout.errors)} (see report.md)")
    click.echo(f"decisions     : {len(result.decisions)}")
    if result.problems:
        click.echo(f"verification  : {len(result.problems)} problem(s) (see report.md)")
    if result.handoff_path:
        click.echo(f"handoff       : {result.handoff_path}")
    click.echo(
        "wrote         : paper.md, brief.md, analysis.*, papers.*, evidence.*, report.md"
    )


def _show_plan(instruction: str, settings, preset_plan: list[SubQuestion]) -> None:
    click.echo(f"instruction    : {instruction}")
    click.echo(describe(settings))
    try:
        client = get_client(settings.model or None, settings.backend)
        click.echo(f"backend        : {client.model} ({type(client).__name__})")
    except RuntimeError as exc:
        click.echo(f"backend        : unavailable - {exc}")
    if preset_plan:
        click.echo("plan           : (from task file)")
        for q in preset_plan:
            click.echo(f"  {q.id}: {q.question}")
    else:
        click.echo("plan           : generated by the planner at run time")


def _review_plan(
    instruction: str, preset_plan: list[SubQuestion], settings
) -> list[SubQuestion] | None:
    """Let the user edit the plan before the run. Returns None to abort.

    With a task-file plan the questions are edited directly; otherwise the
    planner drafts them first (one model call) and the edited plan skips it.
    """
    if not preset_plan:
        try:
            client = get_client(settings.model or None, settings.backend)
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
        try:
            preset_plan = make_plan(instruction, client).sub_questions
        except LLMError as exc:
            raise click.ClickException(str(exc)) from exc

    numbered = [
        f"{i + 1}. {q.question}" for i, q in enumerate(preset_plan)
    ]
    edited = click.edit("\n".join(numbered), extension=".txt")
    if edited is None:
        click.echo("plan unchanged")
        return preset_plan

    seen: set[str] = set()
    out: list[SubQuestion] = []
    for line in edited.splitlines():
        text = line.strip()
        text = text.split(". ", 1)[1] if text[:2].rstrip(".").isdigit() and ". " in text else text
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(SubQuestion(f"Q{len(out) + 1}", text))
    if not out:
        click.echo("empty plan - aborting")
        return None
    return out


@main.group()
def handoff() -> None:
    """Review and act on proposed decisions (autopilot handoff)."""


@handoff.command("list")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
                default=Path("handoff.json"))
def handoff_list(path: Path) -> None:
    """Show every decision and its status."""
    instruction, items = handoff_mod.load(path)
    click.echo(f"instruction: {instruction}")
    if not items:
        click.echo("no decisions")
    for item in items:
        click.echo(f"{item.id:4} [{item.status:11}] {item.topic}: {item.action}")


@handoff.command("approve")
@click.argument("item_id")
@click.option("--note", default="", help="Why it was approved.")
@click.option("--path", type=click.Path(path_type=Path), default=Path("handoff.json"))
def handoff_approve(item_id: str, note: str, path: Path) -> None:
    """Mark a decision as approved for implementation."""
    _set(path, item_id, "approved", note)


@handoff.command("reject")
@click.argument("item_id")
@click.option("--note", default="", help="Why it was rejected.")
@click.option("--path", type=click.Path(path_type=Path), default=Path("handoff.json"))
def handoff_reject(item_id: str, note: str, path: Path) -> None:
    """Mark a decision as rejected."""
    _set(path, item_id, "rejected", note)


@handoff.command("done")
@click.argument("item_id")
@click.option("--note", default="", help="What was implemented, PR link, etc.")
@click.option("--path", type=click.Path(path_type=Path), default=Path("handoff.json"))
def handoff_done(item_id: str, note: str, path: Path) -> None:
    """Mark a decision as implemented."""
    _set(path, item_id, "implemented", note)


@handoff.command("show")
@click.argument("item_id")
@click.option("--path", type=click.Path(path_type=Path), default=Path("handoff.json"))
def handoff_show(item_id: str, path: Path) -> None:
    """Show one decision with its rationale and sources."""
    instruction, items = handoff_mod.load(path)
    match = next((i for i in items if i.id == item_id), None)
    if match is None:
        raise click.ClickException(f"no handoff item {item_id!r}")
    click.echo(handoff_mod.to_markdown(instruction, [match]))


def _set(path: Path, item_id: str, status: str, note: str) -> None:
    try:
        item = handoff_mod.set_status(path, item_id, status, note)
    except (KeyError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{item.id}: now {item.status}")


@main.command()
def scouts() -> None:
    """List available scouts and the keys they optionally use."""
    click.echo("arxiv            - no key")
    click.echo("wikipedia        - no key")
    click.echo("semantic_scholar - no key (rate limited)")
    click.echo("github           - no key (rate limited; GITHUB_TOKEN recommended)")
    click.echo("web              - requires TAVILY_API_KEY (no keyless fallback)")
    click.echo("pdf              - local/open-access PDF full text; uses pypdf")


@main.command()
@click.argument("path", type=click.Path(path_type=Path), default=Path("."))
@click.option("--force", is_flag=True, help="Overwrite an existing trawl.toml.")
def init(path: Path, force: bool) -> None:
    """Scaffold a trawl.toml project config."""
    try:
        file = write_example(path, force=force)
    except FileExistsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"wrote {file}")


@main.command()
def doctor() -> None:
    """Show the resolved model backend, config and optional dependencies."""
    try:
        settings = load_settings()
        click.echo(describe(settings))
    except (ValueError, OSError) as exc:
        click.echo(f"config error: {exc}")
        settings = None
    try:
        client = get_client(settings.model or None if settings else None,
                            settings.backend if settings else "auto")
        click.echo(f"model backend: {client.model} ({type(client).__name__})")
    except RuntimeError as exc:
        click.echo(f"model backend: unavailable - {exc}")
    for module in ("pypdf",):
        try:
            __import__(module)
            click.echo(f"{module}: installed")
        except ImportError:
            click.echo(f"{module}: not installed")


if __name__ == "__main__":
    main()
