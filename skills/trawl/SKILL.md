---
name: trawl
description: Deep, source-grounded research for technical topics. Use when a task needs evidence from papers or docs, a comparative analysis of methods, a proposed system design, or an implementation brief. Runs the trawl MCP tools (or CLI) and returns citable findings.
---

# trawl

trawl is a research agent, not a search box. It scouts sources, reads
full-text papers, compares methods, and writes a grounded proposal. Every
factual claim in its output cites an evidence ID.

## When to use it

- The user asks how several approaches compare, what the literature says, or
  which algorithm to implement.
- You need a design proposal with baselines, ablations, metrics, and
  acceptance criteria.
- You need an implementation brief you can act on.

Do not use it for a quick definition or a single known fact; use normal
search or docs.

## How to run it

Preferred: the MCP tools exposed by `trawl mcp`.

1. `trawl_research_start` with `{instruction, output?, sources?, depth?, preset?}`.
   It returns a `run_id` immediately.
2. Poll `trawl_research_status` with `{run_id, tail: 20}` until the status is
   `completed` or `failed`. Runs take minutes, so do not block one tool call.
3. Read `trawl_research_result` for the proposal thesis and confidence,
   decisions, verification problems, and artifacts.
4. To dig further, start a new run whose instruction includes the open `gaps`
   or unresolved contradictions from the analysis.

CLI fallback:

```powershell
trawl research "..." -o runs/topic --preset survey
```

## Reading the outputs

Read in this order:

1. `report.md` - run health (scout errors, papers analyzed). If most papers
   are abstract-only, treat detailed claims as unverified.
2. `paper.md` - the main deliverable: analysis, proposed system, experiment
   plan, critique.
3. `handoff.json` - machine-readable decisions (`id`, `status`, `evidence`,
   `sources`). Use `trawl_handoff` to list/show/approve/reject/done.
4. `analysis.json` - only for structured fields: `gaps`, `comparisons`,
   `research_proposal`.
5. `evidence.json` - only to resolve a specific `[E...]` citation.
6. `papers.json` - the largest file; read only when you must check original
   paper text.

Do not read every JSON file.

## Acting on results

- Treat `research_proposal.design_choices[].basis` as: `reported finding`
  (sourced), `cross-paper synthesis` (trawl's inference), or `hypothesis`
  (unverified).
- Before implementing, check `proposal_critique` and
  `unsupported_assumptions`.
- Approve or reject handoff items explicitly instead of silently implementing
  proposals.
- Cite evidence IDs when you report findings back to the user.

## Configuration

Set `TRAWL_LLM_BASE_URL`, `TRAWL_LLM_API_KEY`, and optionally
`TRAWL_LLM_MODEL`. Optional scout keys: `TAVILY_API_KEY`, `GITHUB_TOKEN`,
`S2_API_KEY`.
