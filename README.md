# trawl (Experimental)

Made for the #BuiltWithSavant contextmaxxing contest

Trawl is a grounded AI research agent. You give it an instruction; it scouts the
internet, Wikipedia, arXiv, Semantic Scholar, GitHub and local PDFs,
fetches accessible full-text papers, analyzes them comparatively with a
long-context model like SubQ Savant, and writes a **research report** plus an
**implementation brief** with page-grounded evidence.

The point is anti-slop: the writer can only use what the evidence store
contains. A verifier strips unknown citations and reports uncited claims
and citations with weak lexical overlap (a warning heuristic, not semantic proof).

![trawl demo](media/trawl-demo.gif)

A longer 16:9 advert with a soundtrack is available at [media/trawl-advert.mp4](media/trawl-advert.mp4).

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

## Long-context research with SubQ Savant

Research quality is mostly a context problem: the hard part is holding many
sources in view at once and reasoning across them. trawl is built for a
long-context model like SubQ Savant (`subq-savant-latest`, called through the
OpenAI-compatible Responses API) and spends that context deliberately.

Every analysis round sends the model the **entire evidence store and every
available paper at once** - not a top-k retrieval slice, and not one summary
per paper. By default that is up to 8 papers (`--max-papers`), each up to
120,000 extracted characters, with PDF page markers preserved and every record
labeled `full_text`, `truncated` or `abstract_only`. Nothing is silently
dropped, and an abstract is never presented as a full-text read.

Compared with a lower-context pipeline that has to chunk, embed, retrieve and
re-summarize, this buys:

- **Cross-paper reasoning in one pass.** The analyst can compare mechanisms
  directly, spot where two papers share an assumption, notice when their
  results are not comparable, and surface contradictions instead of averaging
  them away across separate summaries.
- **No telephone game.** A retrieval pipeline summarizes chunks, then
  summarizes the summaries; every hop loses detail and can drift from the
  source. trawl's analyst reads the source text itself.
- **Grounded synthesis.** Because the corpus and the evidence IDs are in view
  together, a proposed component can name the paper and page that motivated
  it, and the verifier checks those citations against the same store.
- **Compounding rounds.** With `-d/--depth N`, the analyst's gaps and
  contradictions become new sub-questions; the next round scouts them, merges
  the evidence, and re-analyzes the expanded corpus. The store only grows, so
  later rounds reason over everything earlier rounds found.

A smaller-context model can still write a plausible report, but it has to
decide what to forget before it knows what matters. trawl defers that decision
to the end: the writer may only use what the evidence store contains, and the
verifier audits the citations.

## Install

Prebuilt binaries for Windows, Linux and macOS (amd64 and arm64) are attached
to each [GitHub release](https://github.com/Noriegoh/trawl/releases). Unzip the
archive for your platform and run the setup wizard once:

```powershell
.\trawl.exe setup      # ./trawl setup on Linux/macOS
```

Alternatively install or build from source (requires Go 1.25+):

```powershell
go install github.com/Noriegoh/trawl/cmd/trawl@latest
# or, from a checkout:
go build -o trawl.exe ./cmd/trawl
.\trawl.exe setup
```

`trawl setup` copies the binary to a user bin directory
(`%LOCALAPPDATA%\trawl\bin` on Windows, `~/.local/bin` elsewhere), offers to add
it to your PATH, and saves the model API URL and key to a user-scoped `.env`
(`%APPDATA%\trawl\.env` on Windows, `$XDG_CONFIG_HOME/trawl/.env` elsewhere).
It also accepts the optional scout credentials (`TAVILY_API_KEY`,
`GITHUB_TOKEN`, `S2_API_KEY`), keeping any saved value when you leave a prompt
blank, offers install instructions when the optional `agent-browser` CLI is
missing, and installs the agent skill for Copilot. Re-run it any time to
change the URL or a key, or use flags for unattended installs:

```powershell
trawl setup --path user --base-url https://api.subq.ai/v1/ --api-key $env:TRAWL_LLM_API_KEY
```

After setup, `trawl --version` works from a new shell.

Or run it directly during development:

```powershell
go run ./cmd/trawl research "rope scaling in long-context attention"
```

## Use as a library

The root package is the API surface, so a Go program or agent can call the
pipeline without the CLI:

```go
import (
    "context"

    trawl "github.com/Noriegoh/trawl"
)

result, err := trawl.Run(
    context.Background(),
    "advanced GPU-based hydraulic erosion simulation",
    trawl.DefaultRunConfig("runs/erosion"),
    nil, // nil resolves TRAWL_LLM_BASE_URL / TRAWL_LLM_API_KEY, or pass a client
)
```

## Agent integration (MCP)

`trawl mcp` runs a Model Context Protocol server on stdio, so any MCP-capable
agent host can start background research and act on the results:

```json
{
  "servers": {
    "trawl": { "type": "stdio", "command": "trawl", "args": ["mcp"] }
  }
}
```

Tools: `trawl_research_start`, `trawl_research_status`, `trawl_research_result`,
`trawl_research_cancel`, `trawl_handoff` (list/show/approve/reject/done),
`trawl_adoption_report`, `trawl_inspect_run`, `trawl_scouts`, and `trawl_doctor`. Research runs in the
background and returns a `run_id`, so an agent polls status instead of blocking
on a long call; progress events are included in each status snapshot.
`trawl_research_start` accepts the same run settings as the CLI and config
files (sources, local PDFs, depth/preset, per-source and source budgets,
recency, domain filters, audience, page/paper limits, model/backend, handoff),
plus optional `task_file` and `config_file` inputs. Agent-coordinated runs
default to a temp directory (reported back as `output_dir`) instead of the
workspace; pass `output` when a human should keep the artifacts.

A ready-to-use agent skill lives at
[agent-plugin/skills/trawl/SKILL.md](agent-plugin/skills/trawl/SKILL.md): it
explains when to call trawl and which output files to read (and which to
ignore). `trawl setup` installs it for Copilot into
`~/.copilot/skills/trawl/` (skip with `--skill skip`, or target another
directory with `--skill-dir`), and release archives include `SKILL.md` for
manual use with other agent harnesses (`.claude/skills/`, `.agents/skills/`).

The skill and the MCP server are also packaged as an Agent Plugins 1.0 plugin
in [agent-plugin/](agent-plugin/): `plugin.json`
plus `mcp.json` (launches `trawl mcp`) and the skill. Install it from a plugin
marketplace, or point your agent host at that directory.

## Use

```powershell
trawl research "how do state-space models compare to transformers for long-context reasoning"
trawl research "rope scaling in long-context attention" --pdf .\papers\rope.pdf -s arxiv -s semantic_scholar --max-papers 8
trawl research "mixture of experts routing" -d 3      # dig deeper: up to 3 rounds
trawl research "topic" --quiet                       # suppress live progress (stderr)
trawl handoff list .\runs\<run>\handoff.json          # review proposed decisions
trawl handoff approve D2 --note "matches our constraints" --path .\runs\<run>\handoff.json
trawl handoff done D2 --note "implemented in PR #12"
trawl doctor
trawl scouts
```

Output goes to `runs/<timestamp>/` by default. A new run never reuses a
non-empty directory: if the target already exists it becomes
`runs/<timestamp>-2`, `-3`, and so on (`--resume` is the exception and
continues the exact directory you pass):

- `paper.md` - comparative research report; not a paper-by-paper abstract summary.
- `design_brief.md` - compact, decision-first proposal (components, choices, hypotheses, experiment plan) for an implementing agent.
- `analysis.md` / `analysis.json` - paper-by-paper findings, cross-paper comparisons, and a source-grounded proposed system/algorithm with hypotheses and validation steps.
- `papers.md` / `papers.json` - corpus manifest and extracted full text with page markers and access status.
- `evidence.md` / `evidence.json` - cited claim passages; PDF-derived passages include page numbers.
- `brief.md`, `handoff.*`, `plan.json`, and `report.md`.

## Full-paper analysis

When arXiv or Semantic Scholar returns a relevant paper, trawl attempts to
download its PDF (Semantic Scholar only when it reports an open-access PDF).
User-provided `--pdf` files are included first. PDF text is extracted page by
page; up to `max_papers` documents are sent to the analyst, with at most
120,000 extracted characters per paper. Truncation and abstract-only records
are explicitly marked; trawl does not present an abstract as a full-text read.
Invalid/truncated downloads are reported, and recoverable PDF parser warnings
are recorded in the corpus/report instead of flooding the console. If a
publisher blocks the default agent or serves an HTML landing page, trawl
retries with a browser agent and follows a declared PDF link before falling
back to the abstract.
Scanned/image-only PDFs need OCR, which is not currently supported.

The analyst is asked for paper-level method/assumption/experiment/results/
limitations, cross-paper comparisons, agreements, disagreements, and
non-comparable results, then a source-grounded proposed system/algorithm and
validation plan. Responses use JSON mode and are schema-checked; trawl retries
one malformed analysis and stops rather than writing an empty analysis. The
every stage leaves the output-token limit to the configured endpoint, because
reasoning models can spend a fixed budget entirely on hidden reasoning tokens
and return no visible text. The writer uses that analysis for the final report.
Page-grounded evidence passages are added to the evidence store so claims can
cite the source and page. The lexical citation check is a warning heuristic,
not proof that a citation semantically entails a claim.

## Configuration

Settings are layered; the highest layer wins:

```text
preset  <  project trawl.toml  <  --config file  <  --task file  <  CLI flags
```

- Project config: `trawl.toml`, found by walking up from the current directory to the git root. Scaffold one with `trawl init`.
- Research settings are **not** read from environment variables; use config files or CLI flags. Only credentials (`TRAWL_LLM_*`) and optional scout keys are environment-driven.
- Secrets are **never** in config files: model credentials come from `TRAWL_LLM_BASE_URL` / `TRAWL_LLM_API_KEY`, typically saved by `trawl setup` in the user-scoped `.env`.
- The CLI loads a `.env` from the working directory first, then the user-scoped one. Real environment variables always win, and a missing `.env` is ignored. Keep project `.env` files out of version control; they are already in `.gitignore`.

```toml
[research]
sources = ["arxiv", "wikipedia", "semantic_scholar", "github", "web"]
depth = 1
max_per_source = 3

[constraints]
max_sources = 100
recency_years = 0
allowed_domains = []
exclude_domains = []
must_include = ["https://arxiv.org/abs/2406.09897"]

[output]
# dir = "runs"   # optional output base; unset writes runs/<timestamp>
handoff = true
audience = "engineer"
max_pages = 6

[model]
backend = "auto"   # auto | subq | openai (all use the Responses API)
model = "subq-savant-latest"
```

### Directing the research

```powershell
trawl research "topic" --dry-run              # resolved config + backend, no network
trawl research "topic" --review               # edit the generated plan before running
trawl research "topic" --preset deep          # quick | survey | deep
trawl research "topic" --recency-years 3 --max-sources 50 --audience executive
trawl research --resume -o runs\topic        # continue an interrupted run
```

Runs are checkpointed after scouting and after every analysis round
(`state.json` plus the derived artifacts). If a run stops early - for example
a dropped model connection - nothing is lost: `--resume` reloads the plan,
evidence, papers and latest analysis and continues from the unfinished round
instead of repeating completed work.

While a run is in progress, trawl streams stage events to stderr: planning,
each scout job as it starts and finishes (`[scout 3/15] arxiv [Q2]: 2 evidence`),
paper full-text acquisition, analysis rounds, writing, and verification. The
final file summary still goes to stdout, so progress can be suppressed with
`--quiet` without affecting the result output. SDK users receive the same
events through `RunConfig.Progress` (safe for concurrent use).

### For AI agents

An agent can drive trawl with a task file instead of shell quoting:

```json
{
  "instruction": "how does rope scaling affect long-context retrieval",
  "config": {"sources": ["arxiv", "semantic_scholar"], "depth": 3, "handoff": true},
  "plan": [{"id": "Q1", "question": "rope scaling factors"}, {"id": "Q2", "question": "retrieval benchmarks"}]
}
```

```powershell
trawl research --task task.json
```

`plan` is optional; when present it skips the planner. Pair with `trawl handoff list/approve/done` for the output side.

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

The intended AI model is SubQ Savant, called through its OpenAI-compatible
Responses API (`POST /responses`). Configure it with:

```powershell
$env:TRAWL_LLM_BASE_URL = "https://api.subq.ai/v1/"
$env:TRAWL_LLM_API_KEY = "..."
$env:TRAWL_LLM_MODEL = "subq-savant-latest"
```

`TRAWL_LLM_BASE_URL` can be either the API base (normally ending in `/v1`)
or the full Responses endpoint ending in `/responses`. trawl appends
`/responses` to a base URL, but does not append it twice when already present.
If you see HTTP 404, verify the provider's exact Responses API path and use
that as the base/full endpoint; a configured key alone does not confirm the
URL is valid.

The client sends `instructions`, `input`, and `max_output_tokens`, then reads
the Responses API `output_text`. `backend = "subq"` and `backend = "openai"`
both use this same Responses API adapter; no SubQ-specific SDK is required. `auto` requires endpoint credentials and fails before a run starts
when they are missing. trawl does not substitute a local/extractive model:
every production analysis run goes through the configured Responses API.
Tests inject deterministic fake clients directly; those are not user-facing
backends.

Research-quality controls: query-term matching uses whole terms rather than
substrings; each scout contributes at most one top-ranked evidence sentence
per result, improving source diversity; source-budget selection is stable
across concurrent runs. `max_per_source` caps evidence items per scout and
question. The final report also flags citations with little lexical overlap
with their cited evidence; review these warnings because paraphrases can
legitimately use different vocabulary.

Optional keys: `TAVILY_API_KEY` (better web search; the web scout falls back to keyless DuckDuckGo), `GITHUB_TOKEN` (higher GitHub rate limit), `S2_API_KEY` (higher Semantic Scholar rate limit).

`GITHUB_TOKEN` is only used to raise rate limits for **public** GitHub search; trawl never accesses private repositories. A token with no scopes (or public read only) is sufficient, so don't grant private-repo permissions.

The web scout needs no key: it searches with DuckDuckGo's HTML endpoint and uses Tavily when `TAVILY_API_KEY` is set. If [`agent-browser`](https://github.com/vercel-labs/agent-browser) is installed and on PATH, trawl also uses it to read pages that plain HTTP cannot (JavaScript-heavy or bot-blocked); it is never bundled.

## Tests

```powershell
go test ./...
```

CI runs `gofmt`, the test suite, and a build on Windows, macOS and Linux.

## License

[MIT](LICENSE)
