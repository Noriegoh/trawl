// Package mcpserver exposes trawl to agent hosts over the Model Context
// Protocol (stdio). Research runs execute in the background so an agent can
// poll for status instead of blocking one tool call for minutes.
package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	trawl "github.com/Noriegoh/trawl"
	"github.com/Noriegoh/trawl/internal/config"
	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/records"
)

// New builds the MCP server with every trawl tool registered.
func New(version string) *mcp.Server {
	manager := NewManager(nil)
	server := mcp.NewServer(&mcp.Implementation{Name: "trawl", Version: version}, nil)

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_research_start",
		Description: "Start a background research run (plan, scout, read papers, " +
			"analyze, write). Returns a run_id immediately; poll trawl_research_status " +
			"and then read trawl_research_result.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args researchStartArgs) (*mcp.CallToolResult, any, error) {
		text, err := startResearch(manager, args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_research_status",
		Description: "Show status and recent progress events for a research run. " +
			"Omit run_id to list all runs in this session.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args researchStatusArgs) (*mcp.CallToolResult, any, error) {
		text, err := researchStatus(manager, args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_research_result",
		Description: "Read the outcome of a finished run: proposal thesis and confidence, " +
			"decisions, verification problems, and output artifacts.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args researchResultArgs) (*mcp.CallToolResult, any, error) {
		text, err := researchResult(manager, args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name:        "trawl_research_cancel",
		Description: "Cancel a running research run.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args researchCancelArgs) (*mcp.CallToolResult, any, error) {
		if !manager.Cancel(args.RunID) {
			return nil, nil, fmt.Errorf("unknown run_id %q", args.RunID)
		}
		return nil, jsonText(map[string]any{"run_id": args.RunID, "cancel_requested": true}), nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_adoption_report",
		Description: "Measure how much an implementation adopted a research run's proposal: " +
			"maps each proposal component to implementation evidence, scores influence, and " +
			"suggests the next research questions. Requires model credentials.",
	}, func(ctx context.Context, _ *mcp.CallToolRequest, args adoptionReportArgs) (*mcp.CallToolResult, any, error) {
		text, err := adoptionReport(ctx, args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_handoff",
		Description: "Review or update proposed decisions: action=list, show, approve, " +
			"reject, or done (with item_id and optional note).",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args handoffArgs) (*mcp.CallToolResult, any, error) {
		text, err := runHandoff(args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name: "trawl_inspect_run",
		Description: "Inspect an existing run directory: artifact sizes, run health report, " +
			"gaps, proposal summary, handoff statuses, and optionally paper.md.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args inspectRunArgs) (*mcp.CallToolResult, any, error) {
		text, err := inspectRun(args)
		if err != nil {
			return nil, nil, err
		}
		return nil, text, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name:        "trawl_scouts",
		Description: "List available source scouts and the API keys they optionally use.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args emptyArgs) (*mcp.CallToolResult, any, error) {
		return nil, scoutsReport(), nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name:        "trawl_doctor",
		Description: "Show resolved configuration and whether the model backend is available.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, args emptyArgs) (*mcp.CallToolResult, any, error) {
		return nil, doctorReport(), nil
	})

	return server
}

// Serve runs the MCP server over stdio until the context is cancelled.
func Serve(ctx context.Context, version string) error {
	return New(version).Run(ctx, &mcp.StdioTransport{})
}

type emptyArgs struct{}

type researchStartArgs struct {
	Instruction    string   `json:"instruction,omitempty" jsonschema:"the research instruction (required unless task_file provides one)"`
	TaskFile       string   `json:"task_file,omitempty" jsonschema:"agent task file (.json/.toml) with instruction, config, and plan"`
	ConfigFile     string   `json:"config_file,omitempty" jsonschema:"explicit TOML config file layered over trawl.toml"`
	Output         string   `json:"output,omitempty" jsonschema:"output directory; defaults to a temp run directory"`
	Sources        []string `json:"sources,omitempty" jsonschema:"scouts to enable: arxiv, wikipedia, semantic_scholar, github, web (local PDFs go in pdfs)"`
	PDFs           []string `json:"pdfs,omitempty" jsonschema:"local PDF files to ingest"`
	Depth          int      `json:"depth,omitempty" jsonschema:"research rounds 1-5; more rounds dig into gaps"`
	Preset         string   `json:"preset,omitempty" jsonschema:"quick, survey, or deep"`
	MaxPerSource   int      `json:"max_per_source,omitempty" jsonschema:"max evidence items per source per question"`
	MaxSources     *int     `json:"max_sources,omitempty" jsonschema:"hard cap on unique sources; 0 = unlimited"`
	RecencyYears   *int     `json:"recency_years,omitempty" jsonschema:"only sources from the last N years; 0 = any"`
	AllowedDomains []string `json:"allowed_domains,omitempty" jsonschema:"restrict scouting to these domains"`
	ExcludeDomains []string `json:"exclude_domains,omitempty" jsonschema:"skip these domains"`
	MustInclude    []string `json:"must_include,omitempty" jsonschema:"URLs that must be included in the evidence"`
	Handoff        *bool    `json:"handoff,omitempty" jsonschema:"write handoff.json/handoff.md (default true)"`
	Audience       string   `json:"audience,omitempty" jsonschema:"reader of the paper: engineer, researcher, executive"`
	MaxPages       int      `json:"max_pages,omitempty" jsonschema:"maximum pages of the generated paper"`
	MaxPapers      int      `json:"max_papers,omitempty" jsonschema:"maximum full-text papers to analyze"`
	Model          string   `json:"model,omitempty" jsonschema:"model name; defaults to config or TRAWL_LLM_MODEL"`
	Backend        string   `json:"backend,omitempty" jsonschema:"LLM backend: auto, subq, openai (credentials come from env vars)"`
}

type researchStatusArgs struct {
	RunID string `json:"run_id,omitempty" jsonschema:"run id from trawl_research_start; omit to list runs"`
	Tail  int    `json:"tail,omitempty" jsonschema:"number of most recent progress events (default 20)"`
}

type researchResultArgs struct {
	RunID string `json:"run_id" jsonschema:"run id from trawl_research_start"`
}

type researchCancelArgs struct {
	RunID string `json:"run_id" jsonschema:"run id from trawl_research_start"`
}

type handoffArgs struct {
	Action string `json:"action" jsonschema:"one of: list, show, approve, reject, done"`
	ItemID string `json:"item_id,omitempty" jsonschema:"decision id such as D2; required except for list"`
	Note   string `json:"note,omitempty" jsonschema:"why it was approved/rejected, or what was implemented"`
	Path   string `json:"path,omitempty" jsonschema:"handoff.json path; defaults to handoff.json"`
}

type inspectRunArgs struct {
	RunDir       string `json:"run_dir" jsonschema:"run output directory to inspect"`
	IncludePaper bool   `json:"include_paper,omitempty" jsonschema:"include paper.md (truncated at 40k characters)"`
}

type adoptionReportArgs struct {
	RunDir            string `json:"run_dir" jsonschema:"research run directory containing analysis.json"`
	ImplementationDir string `json:"implementation_dir" jsonschema:"directory containing the implementation to audit"`
	Output            string `json:"output,omitempty" jsonschema:"output directory for adoption.json/md; defaults to run_dir"`
}

func startResearch(manager *Manager, args researchStartArgs) (string, error) {
	instruction, runConfig, err := resolveRun(args)
	if err != nil {
		return "", err
	}
	job := manager.Start(instruction, runConfig)
	return jsonText(map[string]any{
		"run_id":     job.ID,
		"status":     StatusRunning,
		"output_dir": runConfig.OutputDir,
		"next":       "Poll trawl_research_status, then read trawl_research_result.",
	}), nil
}

func resolveRun(args researchStartArgs) (string, trawl.RunConfig, error) {
	cliLayer := map[string]any{}
	if args.Output != "" {
		cliLayer["output"] = args.Output
	}
	if len(args.Sources) > 0 {
		cliLayer["sources"] = args.Sources
	}
	if args.Depth > 0 {
		cliLayer["depth"] = args.Depth
	}
	if args.MaxPerSource > 0 {
		cliLayer["max_per_source"] = args.MaxPerSource
	}
	if args.MaxSources != nil {
		cliLayer["max_sources"] = *args.MaxSources
	}
	if args.RecencyYears != nil {
		cliLayer["recency_years"] = *args.RecencyYears
	}
	if len(args.AllowedDomains) > 0 {
		cliLayer["allowed_domains"] = args.AllowedDomains
	}
	if len(args.ExcludeDomains) > 0 {
		cliLayer["exclude_domains"] = args.ExcludeDomains
	}
	if len(args.MustInclude) > 0 {
		cliLayer["must_include"] = args.MustInclude
	}
	if args.Handoff != nil {
		cliLayer["handoff"] = *args.Handoff
	}
	if args.MaxPages > 0 {
		cliLayer["max_pages"] = args.MaxPages
	}
	if args.MaxPapers > 0 {
		cliLayer["max_papers"] = args.MaxPapers
	}
	if args.Model != "" {
		cliLayer["model"] = args.Model
	}
	if args.Backend != "" {
		cliLayer["backend"] = args.Backend
	}
	if args.Audience != "" {
		cliLayer["audience"] = args.Audience
	}
	settings, err := config.Load(config.LoadOptions{
		CLI: cliLayer, ConfigPath: args.ConfigFile, Preset: args.Preset, TaskFile: args.TaskFile,
	})
	if err != nil {
		return "", trawl.RunConfig{}, err
	}
	instruction := args.Instruction
	if instruction == "" && args.TaskFile != "" {
		instruction = config.TaskInstruction(args.TaskFile)
	}
	if instruction == "" {
		return "", trawl.RunConfig{}, errors.New(
			"instruction is required (or provide task_file with an instruction)",
		)
	}
	plan := []records.SubQuestion{}
	if args.TaskFile != "" {
		plan, err = config.TaskSubQuestions(args.TaskFile)
		if err != nil {
			return "", trawl.RunConfig{}, err
		}
	}
	if _, err := llm.GetClient(settings.Model, settings.Backend); err != nil {
		return "", trawl.RunConfig{}, err
	}
	outputDir := settings.Output
	if outputDir == "" {
		// Agent-coordinated runs are usually read by the agent, not a human,
		// so keep them out of the workspace by default.
		outputDir = filepath.Join(os.TempDir(), "trawl", filepath.Base(trawl.DefaultRunDir()))
	}
	outputDir = trawl.UniqueRunDir(outputDir)
	return instruction, trawl.RunConfig{
		OutputDir:      outputDir,
		Sources:        settings.Sources,
		PDFPaths:       args.PDFs,
		MaxPerSource:   settings.MaxPerSource,
		Model:          settings.Model,
		Depth:          settings.Depth,
		Handoff:        settings.Handoff,
		MaxSources:     settings.MaxSources,
		RecencyYears:   settings.RecencyYears,
		AllowedDomains: settings.AllowedDomains,
		ExcludeDomains: settings.ExcludeDomains,
		MustInclude:    settings.MustInclude,
		Audience:       settings.Audience,
		MaxPages:       settings.MaxPages,
		MaxPapers:      settings.MaxPapers,
		PresetPlan:     plan,
		Backend:        settings.Backend,
	}, nil
}

func researchStatus(manager *Manager, args researchStatusArgs) (string, error) {
	if args.RunID == "" {
		return jsonText(map[string]any{"runs": manager.List()}), nil
	}
	job, ok := manager.Get(args.RunID)
	if !ok {
		return "", fmt.Errorf("unknown run_id %q; omit run_id to list runs", args.RunID)
	}
	tail := args.Tail
	if tail <= 0 {
		tail = 20
	}
	return jsonText(job.Snapshot(tail)), nil
}

func researchResult(manager *Manager, args researchResultArgs) (string, error) {
	job, ok := manager.Get(args.RunID)
	if !ok {
		return "", fmt.Errorf("unknown run_id %q", args.RunID)
	}
	snapshot := job.Snapshot(0)
	if snapshot.Result == nil {
		return jsonText(map[string]any{
			"run_id":     snapshot.RunID,
			"status":     snapshot.Status,
			"error":      snapshot.Error,
			"last_event": snapshot.LastEvent,
			"message":    "Run has not completed; poll trawl_research_status.",
		}), nil
	}
	return jsonText(snapshot.Result), nil
}

func runHandoff(args handoffArgs) (string, error) {
	path := args.Path
	if path == "" {
		path = "handoff.json"
	}
	switch args.Action {
	case "list":
		instruction, items, err := trawl.LoadHandoff(path)
		if err != nil {
			return "", err
		}
		rows := make([]map[string]any, 0, len(items))
		for _, item := range items {
			rows = append(rows, map[string]any{
				"id": item.ID, "status": item.Status, "topic": item.Topic,
				"action": item.Action, "evidence": item.Evidence, "sources": item.Sources,
			})
		}
		return jsonText(map[string]any{"instruction": instruction, "items": rows}), nil
	case "show":
		if args.ItemID == "" {
			return "", errors.New("item_id is required for show")
		}
		instruction, items, err := trawl.LoadHandoff(path)
		if err != nil {
			return "", err
		}
		for _, item := range items {
			if item.ID == args.ItemID {
				return trawl.HandoffToMarkdown(instruction, []records.HandoffItem{item}), nil
			}
		}
		return "", fmt.Errorf("no handoff item %q", args.ItemID)
	case "approve", "reject", "done":
		if args.ItemID == "" {
			return "", fmt.Errorf("item_id is required for %s", args.Action)
		}
		status := map[string]string{
			"approve": "approved", "reject": "rejected", "done": "implemented",
		}[args.Action]
		item, err := trawl.SetStatus(path, args.ItemID, status, args.Note)
		if err != nil {
			return "", err
		}
		return jsonText(item), nil
	default:
		return "", fmt.Errorf(
			"unknown action %q; use list, show, approve, reject, or done", args.Action,
		)
	}
}

func inspectRun(args inspectRunArgs) (string, error) {
	if args.RunDir == "" {
		return "", errors.New("run_dir is required")
	}
	entries, err := os.ReadDir(args.RunDir)
	if err != nil {
		return "", err
	}
	artifacts := []Artifact{}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		artifacts = append(artifacts, Artifact{Name: entry.Name(), Bytes: info.Size()})
	}
	out := map[string]any{"run_dir": args.RunDir, "artifacts": artifacts}
	if report := readCapped(filepath.Join(args.RunDir, "report.md"), 20_000); report != "" {
		out["report_md"] = report
	}
	if raw := readCapped(filepath.Join(args.RunDir, "analysis.json"), 2_000_000); raw != "" {
		var analysis map[string]any
		if json.Unmarshal([]byte(raw), &analysis) == nil {
			out["gaps"] = analysis["gaps"]
			if proposal, ok := analysis["research_proposal"].(map[string]any); ok {
				out["research_proposal"] = map[string]any{
					"thesis":              proposal["thesis"],
					"confidence":          proposal["confidence"],
					"experiment_plan":     proposal["experiment_plan"],
					"testable_hypotheses": proposal["testable_hypotheses"],
				}
			}
		}
	}
	handoffPath := filepath.Join(args.RunDir, "handoff.json")
	if _, err := os.Stat(handoffPath); err == nil {
		if _, items, err := trawl.LoadHandoff(handoffPath); err == nil {
			rows := make([]map[string]any, 0, len(items))
			for _, item := range items {
				rows = append(rows, map[string]any{
					"id": item.ID, "status": item.Status, "topic": item.Topic, "action": item.Action,
				})
			}
			out["handoff"] = rows
		}
	}
	if args.IncludePaper {
		out["paper_md"] = readCapped(filepath.Join(args.RunDir, "paper.md"), 40_000)
	}
	return jsonText(out), nil
}

func adoptionReport(ctx context.Context, args adoptionReportArgs) (string, error) {
	if args.RunDir == "" || args.ImplementationDir == "" {
		return "", errors.New("run_dir and implementation_dir are required")
	}
	data, err := os.ReadFile(filepath.Join(args.RunDir, "analysis.json"))
	if err != nil {
		return "", err
	}
	var analysis map[string]any
	if err := json.Unmarshal(data, &analysis); err != nil {
		return "", fmt.Errorf("invalid analysis.json: %w", err)
	}
	implementation, files, err := trawl.CollectImplementationFiles(args.ImplementationDir, 0)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(implementation) == "" {
		return "", errors.New("no readable implementation files were found")
	}
	client, err := llm.GetClient("", "auto")
	if err != nil {
		return "", err
	}
	report, err := trawl.ReviewAdoption(ctx, trawl.DesignBrief(analysis), implementation, client)
	if err != nil {
		return "", err
	}
	output := args.Output
	if output == "" {
		output = args.RunDir
	}
	if err := trawl.SaveAdoption(output, report); err != nil {
		return "", err
	}
	return jsonText(map[string]any{
		"influence":      trawl.InfluenceScore(report),
		"files_reviewed": files,
		"output_dir":     output,
		"report":         report,
	}), nil
}

func doctorReport() string {
	settings, err := config.Load(config.LoadOptions{})
	if err != nil {
		return "config error: " + err.Error()
	}
	out := map[string]any{"config": config.Describe(settings)}
	client, clientErr := llm.GetClient(settings.Model, settings.Backend)
	if clientErr != nil {
		out["model_backend"] = "unavailable: " + clientErr.Error()
	} else {
		out["model_backend"] = client.Model()
	}
	out["pdf"] = "available (pure-Go extraction)"
	return jsonText(out)
}

func scoutsReport() string {
	return jsonText(map[string]any{"scouts": []map[string]string{
		{"name": "arxiv", "key": "none"},
		{"name": "wikipedia", "key": "none"},
		{"name": "semantic_scholar", "key": "none (rate limited; S2_API_KEY recommended)"},
		{"name": "github", "key": "none (rate limited; GITHUB_TOKEN recommended)"},
		{"name": "web", "key": "none (keyless search; TAVILY_API_KEY improves results, agent-browser optional)"},
		{"name": "pdf", "key": "none (local or open-access PDFs)"},
	}})
}

func jsonText(value any) string {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return fmt.Sprint(value)
	}
	return string(data)
}

func readCapped(path string, limit int64) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	if int64(len(data)) > limit {
		return string(data[:limit]) + fmt.Sprintf("\n...[truncated at %d bytes]", limit)
	}
	return string(data)
}
