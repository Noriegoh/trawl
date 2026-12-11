# trawl

A grounded AI research agent. You give it an instruction; it scouts the
internet, Wikipedia, arXiv, Semantic Scholar, GitHub and local PDFs,
stores every claim as evidence, synthesizes with a long-context model, and
writes a **paper** plus an **implementation brief** where every claim
cites its source.

The point is anti-slop: the writer can only use what the evidence store
contains, and a verifier strips any citation that doesn't resolve.

## Pipeline

```mermaid
flowchart LR
    A[Instruction] --> B[Planner<br/>sub-questions]
    B --> C[Scouts<br/>arxiv · wikipedia · S2 · github · web · pdf]
    C --> D[Evidence store<br/>dedupe · credibility]
    D --> E[Analyst<br/>long-context synthesis]
    E --> F[Decisions<br/>proposed]
    E --> G[Writer<br/>paper + brief]
    G --> H[Verifier<br/>citation gate]
    H --> I[paper.md · brief.md · evidence.* · report.md]
    F --> J[Handoff<br/>handoff.json · handoff.md]
    E -.gaps.-> B
```

## Install

```powershell
pip install -e ".[dev,pdf]"
```

## Use

```powershell
trawl research "how do state-space models compare to transformers for long-context reasoning"
trawl research "rope scaling in long-context attention" --pdf .\papers\rope.pdf -s arxiv -s semantic_scholar
trawl research "mixture of experts routing" -d 3      # dig deeper: up to 3 rounds
trawl handoff list .\runs\<run>\handoff.json          # review proposed decisions
trawl handoff approve D2 --note "matches our constraints" --path .\runs\<run>\handoff.json
trawl handoff done D2 --note "implemented in PR #12"
trawl doctor
trawl scouts
```

Output goes to `runs/<timestamp>/` by default.

## Dig deeper

`-d/--depth N` runs up to `N` research rounds. After each analysis, trawl reads
the reported **gaps**, **contradictions** and thin evidence topics, generates
new sub-questions, scouts them, merges the evidence, and re-analyzes. It stops
early when the analyst reports nothing left to chase. Depth only does something
with a real model backend, since gaps come from the analyst.

## Autopilot handoff

trawl never executes decisions itself. It writes `handoff.json` + `handoff.md`
with each decision as an item: action, alternatives, rationale, cited evidence
IDs and source URLs, plus a `status` (`proposed` → `approved` / `rejected` →
`implemented`). A human reviews it, or an AI coding agent consumes the JSON and
implements approved items. Use `--no-handoff` to skip it.

## Model backend

The intended engine is SubQ Savant. Backends resolve in this order:

1. `subq` Python SDK, if installed.
2. Any OpenAI-compatible endpoint via `TRAWL_LLM_BASE_URL`, `TRAWL_LLM_API_KEY`, `TRAWL_LLM_MODEL`.
3. Offline extractive fallback (grounded, for smoke runs).

Optional keys: `TAVILY_API_KEY` (enables the web scout), `GITHUB_TOKEN` (higher GitHub rate limit).

## Tests

```powershell
pytest
```
