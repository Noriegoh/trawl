"""trawl command line interface."""

from __future__ import annotations

from pathlib import Path

import click

from . import __version__
from . import handoff as handoff_mod
from .llm import get_client
from .pipeline import RunConfig, run
from .records import now_iso


@click.group()
@click.version_option(__version__)
def main() -> None:
    """trawl - grounded AI research: scout, analyze, and write without slop."""


@main.command()
@click.argument("instruction")
@click.option("-o", "--output", "output", type=click.Path(path_type=Path), default=None,
              help="Output directory (default: runs/<timestamp>).")
@click.option("-s", "--source", "sources", multiple=True,
              type=click.Choice(["arxiv", "wikipedia", "semantic_scholar", "github", "web"]),
              help="Scout to enable (repeatable; default: all).")
@click.option("--pdf", "pdfs", multiple=True, type=click.Path(exists=True, path_type=Path),
              help="Local PDF to ingest (repeatable).")
@click.option("-n", "--max-per-source", default=3, show_default=True,
              help="Max evidence items per source per question.")
@click.option("-m", "--model", default=None, help="Model name for the LLM backend.")
@click.option("-d", "--depth", default=1, show_default=True, type=click.IntRange(1, 5),
              help="Research rounds; >1 digs into gaps and contradictions.")
@click.option("--no-handoff", is_flag=True, help="Skip writing handoff.json / handoff.md.")
def research(instruction: str, output: Path | None, sources: tuple[str, ...],
             pdfs: tuple[Path, ...], max_per_source: int, model: str | None,
             depth: int, no_handoff: bool) -> None:
    """Run the full pipeline on INSTRUCTION."""
    out = output or Path("runs") / now_iso().replace(":", "").replace("-", "")
    config = RunConfig(
        output_dir=out,
        sources=list(sources) or None,
        pdf_paths=list(pdfs),
        max_per_source=max_per_source,
        model=model,
        depth=depth,
        handoff=not no_handoff,
    )
    click.echo(f"model backend : {get_client(model).model}")
    click.echo(f"output        : {out}")
    result = run(instruction, config)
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
    click.echo("wrote         : paper.md, brief.md, analysis.md, evidence.*, report.md")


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
    click.echo("pdf              - via --pdf; pypdf recommended for text extraction")


@main.command()
def doctor() -> None:
    """Show the resolved model backend and optional dependencies."""
    client = get_client()
    click.echo(f"model backend: {client.model} ({type(client).__name__})")
    for module in ("pypdf", "subq"):
        try:
            __import__(module)
            click.echo(f"{module}: installed")
        except ImportError:
            click.echo(f"{module}: not installed")


if __name__ == "__main__":
    main()
