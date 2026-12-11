"""trawl command line interface."""

from __future__ import annotations

from pathlib import Path

import click

from . import __version__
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
def research(instruction: str, output: Path | None, sources: tuple[str, ...],
             pdfs: tuple[Path, ...], max_per_source: int, model: str | None) -> None:
    """Run the full pipeline on INSTRUCTION."""
    out = output or Path("runs") / now_iso().replace(":", "").replace("-", "")
    config = RunConfig(
        output_dir=out,
        sources=list(sources) or None,
        pdf_paths=list(pdfs),
        max_per_source=max_per_source,
        model=model,
    )
    click.echo(f"model backend : {get_client(model).model}")
    click.echo(f"output        : {out}")
    result = run(instruction, config)
    click.echo(
        f"evidence      : {len(result.scout.store)} items from "
        f"{result.scout.store.source_count()} sources"
    )
    if result.scout.errors:
        click.echo(f"scout errors  : {len(result.scout.errors)} (see report.md)")
    click.echo(f"decisions     : {len(result.decisions)}")
    if result.problems:
        click.echo(f"verification  : {len(result.problems)} problem(s) (see report.md)")
    click.echo("wrote         : paper.md, brief.md, analysis.md, evidence.*, report.md")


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
