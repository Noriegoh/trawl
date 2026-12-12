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

	followUps := []string{}
	rounds := 1
	for rounds < config.Depth && HasLeads(analysis) {
		newQuestions, err := FollowUpQuestions(
			ctx, plan, analysis, scout.Store, client, len(plan.SubQuestions)+1, 0,
		)
		if err != nil {
			return RunResult{}, err
		}
		if len(newQuestions) == 0 {
			break
		}
		config.report(ProgressEvent{
			Stage: "follow-up",
			Message: fmt.Sprintf(
				"Round %d/%d: %d follow-up questions", rounds+1, config.Depth, len(newQuestions),
			),
		})
		plan.SubQuestions = append(plan.SubQuestions, newQuestions...)
		for _, question := range newQuestions {
			followUps = append(followUps, question.Question)
		}
		deeper := RunScouts(records.ResearchPlan{
			Instruction:     instruction,
			SubQuestions:    newQuestions,
			SuccessCriteria: plan.SuccessCriteria,
		}, scouting)
		for _, item := range deeper.Store.Items() {
			scout.Store.Add(item)
		}
		scout.Errors = append(scout.Errors, deeper.Errors...)
		for name, count := range deeper.PerSource {
			scout.PerSource[name] += count
		}
		papers, paperErrors = CollectPapers(
			scout.Store, config.PDFPaths, PaperQuery(instruction, plan), config.MaxPapers, papers,
		)
		scout.Papers = papers
		scout.Errors = append(scout.Errors, paperErrors...)
		reportPapers(config, papers, paperErrors)
		countPaperEvidence(scout)
		rounds++
		config.report(ProgressEvent{
			Stage: "analyze",
			Message: fmt.Sprintf(
				"Round %d: analyzing %d papers with %d evidence items",
				rounds, len(papers), scout.Store.Len(),
			),
		})
		var roundProblems []string
		analysis, roundProblems, err = analyzeGrounded(ctx, plan, scout, client, papers)
		if err != nil {
			return RunResult{}, err
		}
		analysisProblems = append(analysisProblems, roundProblems...)
		if err := saveProgress(config, scout, papers, plan, analysis); err != nil {
			return RunResult{}, err
		}
		config.report(ProgressEvent{
			Stage: "analyze",
			Message: fmt.Sprintf(
				"Round %d complete: %d paper analyses",
				rounds, len(analysisList(analysis, "paper_analyses")),
			),
		})
	}

	if err := os.MkdirAll(config.OutputDir, 0o755); err != nil {
		return RunResult{}, err
	}
	if err := scout.Store.Save(config.OutputDir); err != nil {
		return RunResult{}, err
	}
	if err := SaveCorpus(config.OutputDir, papers); err != nil {
		return RunResult{}, err
	}
	planJSON, err := PlanJSON(plan)
	if err != nil {
		return RunResult{}, err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "plan.json"), []byte(planJSON), 0o644); err != nil {
		return RunResult{}, err
	}

	decisions := DecisionsFrom(analysis)

	config.report(ProgressEvent{Stage: "write", Message: "Writing research report"})
	rawPaper, err := WritePaper(
		ctx, plan, analysis, scout.Store, client, config.Audience, config.MaxPages,
	)
	if err != nil {
		return RunResult{}, err
	}
	paper, paperProblems := VerifyText(rawPaper, scout.Store)
	config.report(ProgressEvent{Stage: "write", Message: "Writing implementation brief"})
	rawBrief, err := WriteBrief(ctx, plan, analysis, decisions, scout.Store, client)
	if err != nil {
		return RunResult{}, err
	}
	brief, briefProblems := VerifyText(rawBrief, scout.Store)

	if err := os.WriteFile(filepath.Join(config.OutputDir, "paper.md"), []byte(paper), 0o644); err != nil {
		return RunResult{}, err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "brief.md"), []byte(brief), 0o644); err != nil {
		return RunResult{}, err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "analysis.md"), []byte(AnalysisToMarkdown(analysis)), 0o644); err != nil {
		return RunResult{}, err
	}
	analysisJSON, err := json.MarshalIndent(analysis, "", "  ")
	if err != nil {
		return RunResult{}, err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "analysis.json"), analysisJSON, 0o644); err != nil {
		return RunResult{}, err
	}
	designBriefPath := filepath.Join(config.OutputDir, "design_brief.md")
	if err := os.WriteFile(designBriefPath, []byte(DesignBrief(analysis)), 0o644); err != nil {
		return RunResult{}, err
	}

	handoffPath := ""
	if config.Handoff {
		handoffPath = filepath.Join(config.OutputDir, "handoff.json")
		items := BuildHandoff(instruction, decisions, scout.Store)
		if err := SaveHandoff(handoffPath, instruction, items); err != nil {
			return RunResult{}, err
		}
	}

	problems := append([]string{}, analysisProblems...)
	problems = append(problems, paperProblems...)
	problems = append(problems, briefProblems...)
	problems = append(problems, CitationSupportIssues(paper, scout.Store)...)
	problems = append(problems, CitationSupportIssues(brief, scout.Store)...)
	if uncited := UncitedClaims(paper) + UncitedClaims(brief); uncited > 0 {
		problems = append(problems, fmt.Sprintf("%d uncited claim sentence(s) flagged", uncited))
	}
	config.report(ProgressEvent{
		Stage: "verify", Message: fmt.Sprintf("%d problem(s) flagged", len(problems)),
	})

	if err := os.WriteFile(
		filepath.Join(config.OutputDir, "report.md"),
		[]byte(RunReport(instruction, plan, scout, len(scout.Store.Items()), decisions, problems, rounds, followUps)),
		0o644,
	); err != nil {
		return RunResult{}, err
	}
	config.report(ProgressEvent{Stage: "done", Message: "Saved outputs to " + config.OutputDir})

	return RunResult{
		Plan:            plan,
		Scout:           scout,
		Analysis:        analysis,
		Decisions:       decisions,
		Paper:           paper,
		Brief:           brief,
		Problems:        problems,
		Rounds:          rounds,
		FollowUps:       followUps,
		HandoffPath:     handoffPath,
		DesignBriefPath: designBriefPath,
		Papers:          papers,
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
	if err := os.MkdirAll(config.OutputDir, 0o755); err != nil {
		return err
	}
	if err := scout.Store.Save(config.OutputDir); err != nil {
		return err
	}
	if err := SaveCorpus(config.OutputDir, papers); err != nil {
		return err
	}
	planJSON, err := PlanJSON(plan)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "plan.json"), []byte(planJSON), 0o644); err != nil {
		return err
	}
	if analysis == nil {
		return nil
	}
	analysisJSON, err := json.MarshalIndent(analysis, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(config.OutputDir, "analysis.json"), analysisJSON, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(
		filepath.Join(config.OutputDir, "analysis.md"),
		[]byte(AnalysisToMarkdown(analysis)),
		0o644,
	); err != nil {
		return err
	}
	return os.WriteFile(
		filepath.Join(config.OutputDir, "design_brief.md"),
		[]byte(DesignBrief(analysis)),
		0o644,
	)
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
