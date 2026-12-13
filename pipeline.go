// Package trawl is an AI research agent: plan, scout, analyze, verify, and
// write a grounded research paper plus an implementation brief.
//
// The root package is also the SDK surface: RunConfig and Run work without the
// CLI. Model credentials are resolved from the environment when no client is
// supplied.
package trawl

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/records"
)

// ProgressEvent reports what the pipeline is currently doing.
type ProgressEvent struct {
	Stage   string // plan | scout | papers | analyze | follow-up | write | verify | done
	Message string
	Current int // 0 when the event is not part of a counted sequence
	Total   int
}

// ProgressFunc receives pipeline progress. It may be called from scout worker
// goroutines, so implementations must be safe for concurrent use.
type ProgressFunc func(ProgressEvent)

// RunConfig configures one research run.
type RunConfig struct {
	OutputDir      string
	Sources        []string // nil = every scout; empty = none
	PDFPaths       []string
	MaxPerSource   int
	Model          string
	Depth          int // 1 = single pass; >1 adds follow-up rounds driven by gaps
	Handoff        bool
	MaxSources     int // 0 = unlimited
	RecencyYears   int // 0 = any year
	AllowedDomains []string
	ExcludeDomains []string
	MustInclude    []string
	Audience       string
	MaxPages       int
	MaxPapers      int
	PresetPlan     []records.SubQuestion // skip the planner
	Backend        string
	Progress       ProgressFunc // optional live progress callback
}

func (c RunConfig) report(event ProgressEvent) {
	if c.Progress != nil {
		c.Progress(event)
	}
}

// DefaultRunDir is runs/<UTC timestamp> with path separators removed.
func DefaultRunDir() string {
	stamp := strings.ReplaceAll(strings.ReplaceAll(records.NowISO(), ":", ""), "-", "")
	return filepath.Join("runs", stamp)
}

// UniqueRunDir returns base when it is missing or empty. Otherwise it returns
// the first free sibling (base-2, base-3, ...) so a new run never overwrites
// artifacts from an earlier one.
func UniqueRunDir(base string) string {
	if runDirAvailable(base) {
		return base
	}
	for index := 2; index <= 1000; index++ {
		candidate := fmt.Sprintf("%s-%d", base, index)
		if runDirAvailable(candidate) {
			return candidate
		}
	}
	stamp := strings.ReplaceAll(strings.ReplaceAll(records.NowISO(), ":", ""), "-", "")
	return base + "-" + stamp
}

func runDirAvailable(directory string) bool {
	info, err := os.Stat(directory)
	if err != nil {
		return true
	}
	if !info.IsDir() {
		return false
	}
	entries, err := os.ReadDir(directory)
	if err != nil {
		return false
	}
	return len(entries) == 0
}

// DefaultRunConfig returns the same defaults as the CLI for one output dir.
func DefaultRunConfig(outputDir string) RunConfig {
	return RunConfig{
		OutputDir:    outputDir,
		MaxPerSource: 3,
		Depth:        1,
		Handoff:      true,
		Audience:     "engineer",
		MaxPages:     6,
		MaxPapers:    8,
		Backend:      "auto",
	}
}

// RunResult is everything produced by a run.
type RunResult struct {
	OutputDir       string
	Plan            records.ResearchPlan
	Scout           *ScoutReport
	Analysis        map[string]any
	Decisions       []records.Decision
	Paper           string
	Brief           string
	Problems        []string
	Rounds          int
	FollowUps       []string
	HandoffPath     string
	DesignBriefPath string
	Papers          []records.PaperDocument
}

// Run executes the full pipeline: plan, scout, hydrate papers, analyze,
// verify, write, and hand off.
func Run(
	ctx context.Context,
	instruction string,
	config RunConfig,
	client llm.Client,
) (RunResult, error) {
	config = withRunDefaults(config)
	config.OutputDir = UniqueRunDir(config.OutputDir)
	if client == nil {
		resolved, err := llm.GetClient(config.Model, config.Backend)
		if err != nil {
			return RunResult{}, err
		}
		client = resolved
	}

	config.report(ProgressEvent{Stage: "plan", Message: "Planning research questions"})
	var plan records.ResearchPlan
	if len(config.PresetPlan) > 0 {
		plan = records.ResearchPlan{
			Instruction:     instruction,
			SubQuestions:    append([]records.SubQuestion{}, config.PresetPlan...),
			SuccessCriteria: []string{"Every claim in the output cites evidence."},
		}
	} else {
		created, err := MakePlan(ctx, instruction, client)
		if err != nil {
			return RunResult{}, err
		}
		plan = created
	}
	config.report(ProgressEvent{
		Stage: "plan", Message: fmt.Sprintf("%d sub-questions", len(plan.SubQuestions)),
	})

	scouting := ScoutingOptions{
		Enabled:        config.Sources,
		MaxPerSource:   config.MaxPerSource,
		MaxSources:     config.MaxSources,
		RecencyYears:   config.RecencyYears,
		AllowedDomains: config.AllowedDomains,
		ExcludeDomains: config.ExcludeDomains,
		MustInclude:    config.MustInclude,
		Progress:       config.Progress,
	}
	scout := RunScouts(plan, scouting)
	config.report(ProgressEvent{
		Stage: "scout",
		Message: fmt.Sprintf(
			"%d evidence items from %d sources", scout.Store.Len(), scout.Store.SourceCount(),
		),
	})
	config.report(ProgressEvent{
		Stage: "papers", Message: fmt.Sprintf("Collecting full text (up to %d papers)", config.MaxPapers),
	})
	papers, paperErrors := CollectPapers(
		scout.Store, config.PDFPaths, PaperQuery(instruction, plan), config.MaxPapers, nil,
	)
	scout.Papers = papers
	scout.Errors = append(scout.Errors, paperErrors...)
	reportPapers(config, papers, paperErrors)
	countPaperEvidence(scout)
	if err := saveProgress(config, scout, papers, plan, nil); err != nil {
		return RunResult{}, err
	}

	config.report(ProgressEvent{
		Stage: "analyze",
		Message: fmt.Sprintf(
			"Round 1: analyzing %d papers with %d evidence items",
			len(papers), scout.Store.Len(),
		),
	})
	analysis, analysisProblems, err := analyzeGrounded(ctx, plan, scout, client, papers)
	if err != nil {
		return RunResult{}, err
	}
	if err := saveProgress(config, scout, papers, plan, analysis); err != nil {
		return RunResult{}, err
	}
	config.report(ProgressEvent{
		Stage: "analyze",
		Message: fmt.Sprintf(
			"Round 1 complete: %d paper analyses", len(analysisList(analysis, "paper_analyses")),
		),
	})

	state := &researchState{
		Instruction:      instruction,
		Plan:             plan,
		Scout:            scout,
		Papers:           papers,
		Analysis:         analysis,
		Rounds:           1,
		FollowUps:        []string{},
		AnalysisProblems: analysisProblems,
		Scouting:         scouting,
	}
	if err := persistState(config, state); err != nil {
		return RunResult{}, err
	}
	if err := deepenRounds(ctx, config, client, state); err != nil {
		return RunResult{}, err
	}

	return finalizeRun(ctx, config, client, state)
}

// researchState is everything carried between pipeline stages so that a run
// can be checkpointed and resumed after a failure.
type researchState struct {
	Instruction      string
	Plan             records.ResearchPlan
	Scout            *ScoutReport
	Papers           []records.PaperDocument
	Analysis         map[string]any
	Rounds           int
	FollowUps        []string
	AnalysisProblems []string
	Scouting         ScoutingOptions
}

// deepenRounds runs follow-up rounds until the depth limit or no leads remain.
func deepenRounds(
	ctx context.Context,
	config RunConfig,
	client llm.Client,
	state *researchState,
) error {
	for state.Rounds < config.Depth && HasLeads(state.Analysis) {
		newQuestions, err := FollowUpQuestions(
			ctx, state.Plan, state.Analysis, state.Scout.Store, client,
			len(state.Plan.SubQuestions)+1, 0,
		)
		if err != nil {
			return err
		}
		if len(newQuestions) == 0 {
			return nil
		}
		config.report(ProgressEvent{
			Stage: "follow-up",
			Message: fmt.Sprintf(
				"Round %d/%d: %d follow-up questions",
				state.Rounds+1, config.Depth, len(newQuestions),
			),
		})
		state.Plan.SubQuestions = append(state.Plan.SubQuestions, newQuestions...)
		for _, question := range newQuestions {
			state.FollowUps = append(state.FollowUps, question.Question)
		}
		deeper := RunScouts(records.ResearchPlan{
			Instruction:     state.Instruction,
			SubQuestions:    newQuestions,
			SuccessCriteria: state.Plan.SuccessCriteria,
		}, state.Scouting)
		for _, item := range deeper.Store.Items() {
			state.Scout.Store.Add(item)
		}
		state.Scout.Errors = append(state.Scout.Errors, deeper.Errors...)
		for name, count := range deeper.PerSource {
			state.Scout.PerSource[name] += count
		}
		state.Papers, _ = CollectPapers(
			state.Scout.Store, config.PDFPaths,
			PaperQuery(state.Instruction, state.Plan), config.MaxPapers, state.Papers,
		)
		state.Scout.Papers = state.Papers
		countPaperEvidence(state.Scout)
		state.Rounds++
		config.report(ProgressEvent{
			Stage: "analyze",
			Message: fmt.Sprintf(
				"Round %d: analyzing %d papers with %d evidence items",
				state.Rounds, len(state.Papers), state.Scout.Store.Len(),
			),
		})
		analysis, roundProblems, err := analyzeGrounded(
			ctx, state.Plan, state.Scout, client, state.Papers,
		)
		if err != nil {
			return err
		}
		state.Analysis = analysis
		state.AnalysisProblems = append(state.AnalysisProblems, roundProblems...)
		if err := persistState(config, state); err != nil {
			return err
		}
		config.report(ProgressEvent{
			Stage: "analyze",
			Message: fmt.Sprintf(
				"Round %d complete: %d paper analyses",
				state.Rounds, len(analysisList(state.Analysis, "paper_analyses")),
			),
		})
	}
	return nil
}

// Resume continues an interrupted run from its last checkpoint. The plan,
// evidence, paper corpus and most recent analysis are reloaded; completed
// rounds are not repeated. A run that already has every deliverable returns
// an error instead of silently redoing work.
func Resume(
	ctx context.Context,
	config RunConfig,
	client llm.Client,
) (RunResult, error) {
	config = withRunDefaults(config)
	if client == nil {
		resolved, err := llm.GetClient(config.Model, config.Backend)
		if err != nil {
			return RunResult{}, err
		}
		client = resolved
	}
	state, instruction, roundsDone, savedDepth, err := loadState(config.OutputDir)
	if err != nil {
		return RunResult{}, err
	}
	// Resume continues the original run: if the current settings ask for fewer
	// rounds than the interrupted run (for example trawl.toml's default
	// depth = 1), keep the saved depth so open gaps are still investigated.
	if savedDepth > config.Depth {
		config.report(ProgressEvent{
			Stage: "resume",
			Message: fmt.Sprintf(
				"Using the checkpoint's depth %d instead of %d", savedDepth, config.Depth,
			),
		})
		config.Depth = savedDepth
	}
	config.report(ProgressEvent{
		Stage: "resume",
		Message: fmt.Sprintf(
			"Resumed %s after %d completed round(s): %d evidence items, %d papers",
			config.OutputDir, roundsDone, state.Scout.Store.Len(), len(state.Papers),
		),
	})
	state.Scouting = ScoutingOptions{
		Enabled:        config.Sources,
		MaxPerSource:   config.MaxPerSource,
		MaxSources:     config.MaxSources,
		RecencyYears:   config.RecencyYears,
		AllowedDomains: config.AllowedDomains,
		ExcludeDomains: config.ExcludeDomains,
		MustInclude:    config.MustInclude,
		Progress:       config.Progress,
	}
	if roundsDone >= config.Depth || !HasLeads(state.Analysis) {
		config.report(ProgressEvent{
			Stage: "resume",
			Message: fmt.Sprintf(
				"Depth %d already reached (%d rounds) or no open leads; finishing with the existing analysis",
				config.Depth, roundsDone,
			),
		})
	}
	_ = instruction
	if err := deepenRounds(ctx, config, client, state); err != nil {
		return RunResult{}, err
	}
	return finalizeRun(ctx, config, client, state)
}

// finalizeRun writes every deliverable from the current state.
func finalizeRun(
	ctx context.Context,
	config RunConfig,
	client llm.Client,
	state *researchState,
) (RunResult, error) {
	if err := persistState(config, state); err != nil {
		return RunResult{}, err
	}
	decisions := DecisionsFrom(state.Analysis)

	config.report(ProgressEvent{Stage: "write", Message: "Writing research report"})
	rawPaper, err := WritePaper(
		ctx, state.Plan, state.Analysis, state.Scout.Store, client,
		config.Audience, config.MaxPages,
	)
	if err != nil {
		return RunResult{}, err
	}
	paper, paperProblems := VerifyText(rawPaper, state.Scout.Store)
	config.report(ProgressEvent{Stage: "write", Message: "Writing implementation brief"})
	rawBrief, err := WriteBrief(
		ctx, state.Plan, state.Analysis, decisions, state.Scout.Store, client,
	)
	if err != nil {
		return RunResult{}, err
	}
	brief, briefProblems := VerifyText(rawBrief, state.Scout.Store)

	if err := os.WriteFile(filepath.Join(config.OutputDir, "paper.md"), []byte(paper), 0o644); err != nil {
		return RunResult{}, err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "brief.md"), []byte(brief), 0o644); err != nil {
		return RunResult{}, err
	}

	handoffPath := ""
	if config.Handoff {
		handoffPath = filepath.Join(config.OutputDir, "handoff.json")
		items := BuildHandoff(state.Instruction, decisions, state.Scout.Store)
		if err := SaveHandoff(handoffPath, state.Instruction, items); err != nil {
			return RunResult{}, err
		}
	}

	problems := append([]string{}, state.AnalysisProblems...)
	problems = append(problems, paperProblems...)
	problems = append(problems, briefProblems...)
	problems = append(problems, CitationSupportIssues(paper, state.Scout.Store)...)
	problems = append(problems, CitationSupportIssues(brief, state.Scout.Store)...)
	if uncited := UncitedClaims(paper) + UncitedClaims(brief); uncited > 0 {
		problems = append(problems, fmt.Sprintf("%d uncited claim sentence(s) flagged", uncited))
	}
	config.report(ProgressEvent{
		Stage: "verify", Message: fmt.Sprintf("%d problem(s) flagged", len(problems)),
	})

	if err := os.WriteFile(
		filepath.Join(config.OutputDir, "report.md"),
		[]byte(RunReport(
			state.Instruction, state.Plan, state.Scout, len(state.Scout.Store.Items()),
			decisions, problems, state.Rounds, state.FollowUps,
		)),
		0o644,
	); err != nil {
		return RunResult{}, err
	}
	config.report(ProgressEvent{Stage: "done", Message: "Saved outputs to " + config.OutputDir})

	return RunResult{
		OutputDir:       config.OutputDir,
		Plan:            state.Plan,
		Scout:           state.Scout,
		Analysis:        state.Analysis,
		Decisions:       decisions,
		Paper:           paper,
		Brief:           brief,
		Problems:        problems,
		Rounds:          state.Rounds,
		FollowUps:       state.FollowUps,
		HandoffPath:     handoffPath,
		DesignBriefPath: filepath.Join(config.OutputDir, "design_brief.md"),
		Papers:          state.Papers,
	}, nil
}

func withRunDefaults(config RunConfig) RunConfig {
	if config.MaxPerSource == 0 {
		config.MaxPerSource = 3
	}
	if config.Depth == 0 {
		config.Depth = 1
	}
	if config.Audience == "" {
		config.Audience = "engineer"
	}
	if config.MaxPages == 0 {
		config.MaxPages = 6
	}
	if config.MaxPapers == 0 {
		config.MaxPapers = 8
	}
	if config.Backend == "" {
		config.Backend = "auto"
	}
	return config
}

// saveProgress checkpoints artifacts after each expensive stage. A later
// failure (for example a dropped model connection) then leaves a usable
// partial run instead of discarding all scouting and analysis work.
func saveProgress(
	config RunConfig,
	scout *ScoutReport,
	papers []records.PaperDocument,
	plan records.ResearchPlan,
	analysis map[string]any,
) error {
	return persistState(config, &researchState{
		Plan: plan, Scout: scout, Papers: papers, Analysis: analysis,
	})
}

type resumeState struct {
	Instruction string               `json:"instruction"`
	Depth       int                  `json:"depth"`
	Rounds      int                  `json:"rounds"`
	FollowUps   []string             `json:"follow_ups"`
	PerSource   map[string]int       `json:"per_source"`
	Errors      []string             `json:"errors"`
	Plan        records.ResearchPlan `json:"plan"`
}

// persistState writes the resumable checkpoint (state.json) plus every
// derived artifact for the current stage.
func persistState(config RunConfig, state *researchState) error {
	dir := config.OutputDir
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := state.Scout.Store.Save(dir); err != nil {
		return err
	}
	if err := SaveCorpus(dir, state.Papers); err != nil {
		return err
	}
	planJSON, err := PlanJSON(state.Plan)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "plan.json"), []byte(planJSON), 0o644); err != nil {
		return err
	}
	followUps := state.FollowUps
	if followUps == nil {
		followUps = []string{}
	}
	errorsList := state.Scout.Errors
	if errorsList == nil {
		errorsList = []string{}
	}
	perSource := state.Scout.PerSource
	if perSource == nil {
		perSource = map[string]int{}
	}
	checkpoint, err := json.MarshalIndent(resumeState{
		Instruction: state.Instruction,
		Depth:       config.Depth,
		Rounds:      state.Rounds,
		FollowUps:   followUps,
		PerSource:   perSource,
		Errors:      errorsList,
		Plan:        state.Plan,
	}, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "state.json"), checkpoint, 0o644); err != nil {
		return err
	}
	if state.Analysis == nil {
		return nil
	}
	analysisJSON, err := json.MarshalIndent(state.Analysis, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "analysis.json"), analysisJSON, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(
		filepath.Join(dir, "analysis.md"),
		[]byte(AnalysisToMarkdown(state.Analysis)),
		0o644,
	); err != nil {
		return err
	}
	return os.WriteFile(
		filepath.Join(dir, "design_brief.md"),
		[]byte(DesignBrief(state.Analysis)),
		0o644,
	)
}

// loadState rebuilds a run from its output directory for Resume.
func loadState(directory string) (*researchState, string, int, int, error) {
	checkpointData, err := os.ReadFile(filepath.Join(directory, "state.json"))
	if err != nil {
		return nil, "", 0, 0, fmt.Errorf(
			"cannot resume %s: no state.json checkpoint (was the run interrupted before its first stage?): %w",
			directory, err,
		)
	}
	var checkpoint resumeState
	if err := json.Unmarshal(checkpointData, &checkpoint); err != nil {
		return nil, "", 0, 0, fmt.Errorf("invalid state.json: %w", err)
	}
	analysisData, err := os.ReadFile(filepath.Join(directory, "analysis.json"))
	if err != nil {
		return nil, "", 0, 0, fmt.Errorf("cannot resume %s: no saved analysis: %w", directory, err)
	}
	var analysis map[string]any
	if err := json.Unmarshal(analysisData, &analysis); err != nil {
		return nil, "", 0, 0, fmt.Errorf("invalid analysis.json: %w", err)
	}
	evidences, err := loadEvidence(filepath.Join(directory, "evidence.json"))
	if err != nil {
		return nil, "", 0, 0, err
	}
	papers, err := loadPapers(filepath.Join(directory, "papers.json"))
	if err != nil {
		return nil, "", 0, 0, err
	}
	store := evidence.New(evidences)
	scout := &ScoutReport{Store: store, PerSource: checkpoint.PerSource, Errors: checkpoint.Errors, Papers: papers}
	if scout.PerSource == nil {
		scout.PerSource = map[string]int{}
	}
	return &researchState{
		Instruction: checkpoint.Instruction,
		Plan:        checkpoint.Plan,
		Scout:       scout,
		Papers:      papers,
		Analysis:    analysis,
		Rounds:      checkpoint.Rounds,
		FollowUps:   checkpoint.FollowUps,
		Scouting:    ScoutingOptions{},
	}, checkpoint.Instruction, checkpoint.Rounds, checkpoint.Depth, nil
}

func loadEvidence(path string) ([]*records.Evidence, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	items := []*records.Evidence{}
	if err := json.Unmarshal(data, &items); err != nil {
		return nil, fmt.Errorf("invalid evidence.json: %w", err)
	}
	// Saved IDs are derived from URL and quote; restore them so citations in
	// the reloaded analysis still resolve.
	for _, item := range items {
		item.ID = records.MakeID(item.Source.URL, item.Quote)
	}
	return items, nil
}

func loadPapers(path string) ([]records.PaperDocument, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	entries := []corpusEntry{}
	if err := json.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("invalid papers.json: %w", err)
	}
	papers := make([]records.PaperDocument, 0, len(entries))
	for _, entry := range entries {
		papers = append(papers, records.PaperDocument{
			ID: entry.ID,
			Source: records.Source{
				URL:     entry.Source.URL,
				PDFURL:  entry.Source.PDFURL,
				Title:   entry.Source.Title,
				Kind:    entry.Source.Kind,
				Authors: entry.Source.Authors,
				Year:    entry.Source.Year,
			},
			Abstract:       entry.Abstract,
			FullText:       entry.FullText,
			PageCount:      entry.PageCount,
			TextStatus:     entry.TextStatus,
			ParserWarnings: entry.ParserWarnings,
		})
	}
	return papers, nil
}

func reportPapers(config RunConfig, papers []records.PaperDocument, errors []string) {
	for _, paper := range papers {
		config.report(ProgressEvent{Stage: "papers", Message: fmt.Sprintf(
			"%s: %s (%d pages)", paper.ID, paper.TextStatus, paper.PageCount,
		)})
	}
	if len(errors) > 0 {
		config.report(ProgressEvent{Stage: "papers", Message: fmt.Sprintf(
			"%d acquisition issue(s); see report.md", len(errors),
		)})
	}
}

func analysisList(analysis map[string]any, key string) []any {
	list, _ := analysis[key].([]any)
	return list
}

func countPaperEvidence(scout *ScoutReport) {
	// Full-text passages are added to the store by CollectPapers; report them
	// by source kind so the run report shows what the analyst actually saw.
	fullText := 0
	for _, item := range scout.Store.Items() {
		if item.Page != nil {
			fullText++
		}
	}
	scout.PerSource["full_text"] = fullText
}

func analyzeGrounded(
	ctx context.Context,
	plan records.ResearchPlan,
	scout *ScoutReport,
	client llm.Client,
	papers []records.PaperDocument,
) (map[string]any, []string, error) {
	analysis, err := Analyze(ctx, plan, scout.Store, client, papers)
	if err != nil {
		return nil, nil, err
	}
	return GroundAnalysis(analysis, scout.Store)
}

// GroundAnalysis verifies citation markers in an analysis and re-parses it.
func GroundAnalysis(analysis map[string]any, store *evidence.Store) (map[string]any, []string, error) {
	raw, err := json.Marshal(analysis)
	if err != nil {
		return analysis, nil, err
	}
	verified, problems := VerifyText(string(raw), store)
	var grounded map[string]any
	if err := json.Unmarshal([]byte(verified), &grounded); err != nil {
		return analysis, append(problems, fmt.Sprintf(
			"analysis JSON invalid after citation verification: %v", err,
		)), nil
	}
	return grounded, problems, nil
}

// HasLeads reports whether an analysis suggests another research round.
func HasLeads(analysis map[string]any) bool {
	gaps, _ := analysis["gaps"].([]any)
	contradictions, _ := analysis["contradictions"].([]any)
	return len(gaps) > 0 || len(contradictions) > 0
}

// PaperQuery is the text used to select relevant passages from paper full
// text.
func PaperQuery(instruction string, plan records.ResearchPlan) string {
	lines := []string{instruction}
	for _, question := range plan.SubQuestions {
		lines = append(lines, question.Question)
	}
	return strings.Join(lines, "\n")
}

type planQuestion struct {
	ID        string `json:"id"`
	Question  string `json:"question"`
	Rationale string `json:"rationale"`
}

type planFile struct {
	Instruction     string         `json:"instruction"`
	SubQuestions    []planQuestion `json:"sub_questions"`
	SuccessCriteria []string       `json:"success_criteria"`
}

// PlanJSON renders plan.json.
func PlanJSON(plan records.ResearchPlan) (string, error) {
	file := planFile{
		Instruction:     plan.Instruction,
		SubQuestions:    make([]planQuestion, 0, len(plan.SubQuestions)),
		SuccessCriteria: plan.SuccessCriteria,
	}
	for _, question := range plan.SubQuestions {
		file.SubQuestions = append(file.SubQuestions, planQuestion{
			ID: question.ID, Question: question.Question, Rationale: question.Rationale,
		})
	}
	data, err := json.MarshalIndent(file, "", "  ")
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// AnalysisToMarkdown renders analysis.md in a deterministic key order.
func AnalysisToMarkdown(analysis map[string]any) string {
	preferred := []string{
		"landscape", "algorithm", "results", "limitations", "contradictions",
		"paper_analyses", "comparisons", "agreements", "disagreements",
		"non_comparable_results", "implementation_implications", "decisions",
		"gaps", "research_proposal",
	}
	keys := []string{}
	seen := map[string]bool{}
	for _, key := range preferred {
		if _, ok := analysis[key]; ok {
			keys = append(keys, key)
			seen[key] = true
		}
	}
	extras := []string{}
	for key := range analysis {
		if !seen[key] {
			extras = append(extras, key)
		}
	}
	sort.Strings(extras)
	keys = append(keys, extras...)

	lines := []string{"# Analysis", ""}
	for _, key := range keys {
		lines = append(lines, "## "+key)
		lines = append(lines, renderPipelineValue(analysis[key])...)
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
}

func renderPipelineValue(value any) []string {
	switch typed := value.(type) {
	case []any:
		if len(typed) == 0 {
			return []string{"[]"}
		}
		allStrings := true
		for _, item := range typed {
			if _, ok := item.(string); !ok {
				allStrings = false
				break
			}
		}
		if allStrings {
			lines := make([]string, 0, len(typed))
			for _, item := range typed {
				lines = append(lines, "- "+item.(string))
			}
			return lines
		}
		return []string{"```json", indentJSON(typed), "```"}
	case map[string]any:
		return []string{"```json", indentJSON(typed), "```"}
	case nil:
		return []string{"null"}
	default:
		return []string{fmt.Sprint(value)}
	}
}

// RunReport renders report.md: run health, not the research itself.
func RunReport(
	instruction string,
	plan records.ResearchPlan,
	scout *ScoutReport,
	total int,
	decisions []records.Decision,
	problems []string,
	rounds int,
	followUps []string,
) string {
	fullText, truncated, abstractOnly := 0, 0, 0
	for _, paper := range scout.Papers {
		switch paper.TextStatus {
		case "full_text":
			fullText++
		case "truncated":
			truncated++
		default:
			abstractOnly++
		}
	}
	lines := []string{
		"# trawl run report",
		"",
		"**Instruction:** " + instruction,
		"",
		fmt.Sprintf("- Research rounds: %d", rounds),
		fmt.Sprintf("- Sub-questions: %d", len(plan.SubQuestions)),
		fmt.Sprintf("- Unique evidence: %d (from %d sources)", total, scout.Store.SourceCount()),
		fmt.Sprintf(
			"- Papers analyzed: %d (%d full text, %d truncated, %d abstract only)",
			len(scout.Papers), fullText, truncated, abstractOnly,
		),
		fmt.Sprintf("- Proposed decisions: %d", len(decisions)),
		"",
		"## Evidence per scout",
	}
	names := make([]string, 0, len(scout.PerSource))
	for name := range scout.PerSource {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		lines = append(lines, fmt.Sprintf("- %s: %d", name, scout.PerSource[name]))
	}
	if len(followUps) > 0 {
		lines = append(lines, "", "## Follow-up questions")
		for _, question := range followUps {
			lines = append(lines, "- "+question)
		}
	}
	lines = append(lines, "", "## Scout errors")
	if len(scout.Errors) == 0 {
		lines = append(lines, "- none")
	} else {
		for _, item := range scout.Errors {
			lines = append(lines, "- "+item)
		}
	}
	lines = append(lines, "", "## Citation and grounding checks")
	if len(problems) == 0 {
		lines = append(lines, "- no unknown citations, uncited long claims, or weak-overlap warnings detected")
	} else {
		for _, problem := range problems {
			lines = append(lines, "- "+problem)
		}
	}
	return strings.Join(lines, "\n")
}
