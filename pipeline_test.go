package trawl

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/records"
	"github.com/Noriegoh/trawl/internal/scouts"
)

func exists(dir, name string) bool {
	_, err := os.Stat(filepath.Join(dir, name))
	return err == nil
}

func readFile(t *testing.T, dir, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// fakeLLM is a deterministic scripted model for pipeline tests.
type fakeLLM struct {
	model          string
	gaps           bool
	analyses       int
	users          []string
	systems        []string
	emptyWrites    int
	alwaysEmpty    bool
	failAnalysisAt int
}

func (f *fakeLLM) Model() string { return f.model }

func (f *fakeLLM) Complete(
	_ context.Context, system, user string, _ llm.CompletionOptions,
) (string, error) {
	f.systems = append(f.systems, system)
	f.users = append(f.users, user)
	switch {
	case strings.Contains(system, "planning stage") && !strings.Contains(system, "follow-up round"):
		return `{"sub_questions":[{"question":"what is rope","rationale":"core"}],"success_criteria":["cite evidence"]}`, nil
	case strings.Contains(system, "follow-up round"):
		return `{"sub_questions":[{"question":"rope extrapolation limits","rationale":"gap"}]}`, nil
	case strings.Contains(system, "analysis stage"):
		f.analyses++
		if f.failAnalysisAt > 0 && f.analyses == f.failAnalysisAt {
			return "", errors.New("connection dropped")
		}
		var gaps []any
		if f.gaps && f.analyses == 1 {
			gaps = []any{"extrapolation beyond training length"}
		}
		var paperIDs []string
		for _, match := range regexp.MustCompile(`(?m)^### (P[^:]+):`).FindAllStringSubmatch(user, -1) {
			paperIDs = append(paperIDs, match[1])
		}
		return mustJSON(testAnalysis(paperIDs, gaps)), nil
	case strings.Contains(system, "writing stage"):
		if f.alwaysEmpty {
			return "", nil
		}
		if f.emptyWrites > 0 {
			f.emptyWrites--
			return "   \n", nil
		}
		return "A grounded section [Edeadbeef00].", nil
	default:
		return "A grounded section with no fake citations [Edeadbeef00].", nil
	}
}

func testAnalysis(paperIDs []string, gaps []any) map[string]any {
	analyses := []any{}
	for _, id := range paperIDs {
		analyses = append(analyses, map[string]any{
			"paper_id": id, "title": "test paper", "relevance": "direct",
			"relevance_reason": "test relevance", "research_question": "test question",
			"method": "test method", "assumptions": []any{},
			"algorithm_steps": []any{"test step"}, "experimental_setup": "test setup",
			"reported_results": "test results", "limitations": []any{},
			"evidence_ids": []any{},
		})
	}
	if gaps == nil {
		gaps = []any{}
	}
	return map[string]any{
		"landscape":                   "small landscape",
		"algorithm":                   "scale positions",
		"results":                     "",
		"limitations":                 "",
		"contradictions":              []any{},
		"paper_analyses":              analyses,
		"comparisons":                 []any{},
		"agreements":                  []any{},
		"disagreements":               []any{},
		"non_comparable_results":      []any{},
		"implementation_implications": []any{},
		"decisions": []any{
			map[string]any{
				"topic": "scaling", "decision": "use rope", "alternatives": []any{},
				"rationale": "cheap", "evidence_ids": []any{},
			},
		},
		"gaps": gaps,
		"research_proposal": map[string]any{
			"confidence":              "low",
			"thesis":                  "Scale positions as the initial implementation.",
			"components":              []any{},
			"algorithm_steps":         []any{"Scale positions before attention."},
			"design_choices":          []any{},
			"testable_hypotheses":     []any{},
			"validation_plan":         []any{"Compare long-context accuracy."},
			"integration_risks":       []any{},
			"unsupported_assumptions": []any{},
			"experiment_plan": map[string]any{
				"baselines":          []any{"test baseline"},
				"ablations":          []any{"test ablation"},
				"metrics":            []any{"test metric"},
				"datasets_or_inputs": []any{"test input"},
				"milestones": []any{
					map[string]any{"phase": "test", "goal": "test", "exit_criteria": "test"},
				},
				"acceptance_criteria":    []any{"test criterion"},
				"compute_and_data_needs": []any{"test compute"},
			},
			"proposal_critique": map[string]any{
				"weaknesses":                   []any{"test weakness"},
				"missing_evidence":             []any{"test missing evidence"},
				"what_would_change_the_design": []any{"test result"},
			},
		},
	}
}

func mustJSON(value any) string {
	data, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return string(data)
}

func TestPlannerFallsBackOnGarbage(t *testing.T) {
	plan, err := MakePlan(context.Background(), "anything", garbageLLM{})
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.SubQuestions) < 3 {
		t.Fatalf("expected fallback plan with >= 3 questions, got %d", len(plan.SubQuestions))
	}
}

type garbageLLM struct{}

func (garbageLLM) Model() string { return "test-garbage" }

func (garbageLLM) Complete(
	_ context.Context, _, _ string, _ llm.CompletionOptions,
) (string, error) {
	return "not json", nil
}

func TestPipelineEndToEnd(t *testing.T) {
	dir := t.TempDir()
	model := &fakeLLM{model: "fake"}

	result, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Handoff: true},
		model,
	)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"paper.md", "brief.md", "design_brief.md", "evidence.json", "report.md", "handoff.json", "handoff.md", "analysis.json", "plan.json"} {
		if !exists(dir, name) {
			t.Fatalf("missing artifact %s", name)
		}
	}
	if len(result.Decisions) != 1 {
		t.Fatalf("expected 1 decision, got %d", len(result.Decisions))
	}
	if strings.Contains(result.Paper, "Edeadbeef00") {
		t.Fatal("unknown citation should have been removed")
	}
	found := false
	for _, problem := range result.Problems {
		if strings.Contains(problem, "unknown citation") {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected an unknown-citation problem, got %#v", result.Problems)
	}
	if result.Rounds != 1 {
		t.Fatalf("expected 1 round, got %d", result.Rounds)
	}
	proposal, ok := result.Analysis["research_proposal"].(map[string]any)
	if !ok || !strings.HasPrefix(proposal["thesis"].(string), "Scale positions") {
		t.Fatalf("unexpected proposal: %#v", result.Analysis["research_proposal"])
	}
	if !strings.Contains(model.users[len(model.users)-2], "Scale positions as the initial implementation.") {
		t.Fatal("the paper writer should receive the structured proposal")
	}
	if brief := readFile(t, dir, "design_brief.md"); !strings.Contains(brief, "Scale positions as the initial implementation.") {
		t.Fatalf("design brief should lead with the proposal:\n%s", brief)
	}
}

func TestDigDeeperAddsRoundWhenGapsExist(t *testing.T) {
	dir := t.TempDir()
	model := &fakeLLM{model: "fake", gaps: true}

	result, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 3},
		model,
	)
	if err != nil {
		t.Fatal(err)
	}
	if result.Rounds != 2 {
		t.Fatalf("expected 2 rounds, got %d", result.Rounds)
	}
	if len(result.FollowUps) != 1 || result.FollowUps[0] != "rope extrapolation limits" {
		t.Fatalf("unexpected follow-ups: %#v", result.FollowUps)
	}
	if len(result.Plan.SubQuestions) != 2 {
		t.Fatalf("expected follow-up question to join the plan, got %d", len(result.Plan.SubQuestions))
	}
	if model.analyses != 2 {
		t.Fatalf("expected two analyses, got %d", model.analyses)
	}
	report := readFile(t, dir, "report.md")
	if !strings.Contains(report, "Follow-up questions") {
		t.Fatal("report should list follow-up questions")
	}
}

func TestNoHandoffFlagSkipsFiles(t *testing.T) {
	dir := t.TempDir()
	result, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Handoff: false},
		&fakeLLM{model: "fake"},
	)
	if err != nil {
		t.Fatal(err)
	}
	if result.HandoffPath != "" {
		t.Fatalf("unexpected handoff path: %q", result.HandoffPath)
	}
	if exists(dir, "handoff.json") {
		t.Fatal("handoff.json should not be written")
	}
}

func TestEmptyWriterOutputIsRetriedBeforeSaving(t *testing.T) {
	dir := t.TempDir()
	model := &fakeLLM{model: "fake", emptyWrites: 1}

	result, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Handoff: false},
		model,
	)
	if err != nil {
		t.Fatal(err)
	}
	if model.emptyWrites != 0 {
		t.Fatal("the empty writer response should have been retried")
	}
	if strings.TrimSpace(result.Paper) == "" {
		t.Fatal("paper should not be empty")
	}
	if strings.TrimSpace(readFile(t, dir, "paper.md")) == "" {
		t.Fatal("saved paper.md should not be empty")
	}
}

func TestEmptyWriterOutputFailsWithoutSaving(t *testing.T) {
	dir := t.TempDir()
	_, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Handoff: false},
		&fakeLLM{model: "fake", alwaysEmpty: true},
	)
	if err == nil || !strings.Contains(err.Error(), "empty research report twice") {
		t.Fatalf("unexpected error: %v", err)
	}
	if exists(dir, "paper.md") || exists(dir, "brief.md") {
		t.Fatal("empty deliverables must not be saved")
	}
}

func TestRunReportsEveryStage(t *testing.T) {
	dir := t.TempDir()
	var events []ProgressEvent
	_, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{
			OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Handoff: false,
			Progress: func(event ProgressEvent) { events = append(events, event) },
		},
		&fakeLLM{model: "fake"},
	)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, event := range events {
		seen[event.Stage] = true
	}
	for _, stage := range []string{"plan", "scout", "papers", "analyze", "write", "verify", "done"} {
		if !seen[stage] {
			t.Fatalf("missing %q progress stage; got %#v", stage, events)
		}
	}
}

func TestScoutProgressCountsJobs(t *testing.T) {
	const name = "test-progress-scout"
	previous, existed := ScoutRegistry[name]
	ScoutRegistry[name] = func(_ string, _ *scouts.Context) ([]*records.Evidence, error) {
		return []*records.Evidence{
			scouts.MakeEvidence(
				records.NewSource("https://example.test/paper", "paper", "web"),
				"a claim", "a sufficiently long quoted sentence", "topic",
			),
		}, nil
	}
	t.Cleanup(func() {
		if existed {
			ScoutRegistry[name] = previous
		} else {
			delete(ScoutRegistry, name)
		}
	})

	var events []ProgressEvent
	RunScouts(
		records.ResearchPlan{
			Instruction:  "rope",
			SubQuestions: []records.SubQuestion{{ID: "Q1", Question: "rope"}},
		},
		ScoutingOptions{
			Enabled: []string{name}, MaxPerSource: 3,
			Progress: func(event ProgressEvent) { events = append(events, event) },
		},
	)

	var finished *ProgressEvent
	for index := range events {
		if events[index].Total == 1 {
			finished = &events[index]
		}
	}
	if finished == nil || finished.Current != 1 || !strings.Contains(finished.Message, "1 evidence") {
		t.Fatalf("unexpected progress events: %#v", events)
	}
}

func TestFailedLaterRoundKeepsCheckpointedAnalysis(t *testing.T) {
	dir := t.TempDir()
	model := &fakeLLM{model: "fake", gaps: true, failAnalysisAt: 2}

	if _, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 2, Handoff: false},
		model,
	); err == nil {
		t.Fatal("expected the second analysis round to fail")
	}

	for _, name := range []string{
		"analysis.json", "analysis.md", "design_brief.md", "evidence.json",
		"plan.json", "papers.json", "state.json",
	} {
		if !exists(dir, name) {
			t.Fatalf("round 1 checkpoint missing %s after a later failure", name)
		}
	}
	if !strings.Contains(readFile(t, dir, "design_brief.md"), "Scale positions") {
		t.Fatal("checkpoint should contain the round 1 proposal")
	}
	var checkpoint struct {
		Instruction string `json:"instruction"`
		Depth       int    `json:"depth"`
		Rounds      int    `json:"rounds"`
	}
	if err := json.Unmarshal([]byte(readFile(t, dir, "state.json")), &checkpoint); err != nil {
		t.Fatal(err)
	}
	if checkpoint.Rounds != 1 || checkpoint.Instruction != "what is rope" || checkpoint.Depth != 2 {
		t.Fatalf("unexpected checkpoint: %#v", checkpoint)
	}
}

func TestResumeKeepsTheCheckpointDepthWhenSettingsAreLower(t *testing.T) {
	dir := t.TempDir()
	if _, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 2, Handoff: false},
		&fakeLLM{model: "fake", gaps: true, failAnalysisAt: 2},
	); err == nil {
		t.Fatal("expected round 2 to fail so the checkpoint stays at round 1")
	}

	// Resuming with depth 1 (for example trawl.toml's default) must still
	// continue the original depth-2 run while open gaps remain.
	recovered := &fakeLLM{model: "fake", gaps: true}
	result, err := Resume(
		context.Background(),
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 1, Handoff: false},
		recovered,
	)
	if err != nil {
		t.Fatal(err)
	}
	if result.Rounds != 2 || recovered.analyses != 1 {
		t.Fatalf("expected the saved depth 2 to continue with one round, got %d rounds and %d analyses",
			result.Rounds, recovered.analyses)
	}
}

func TestResumeFinishesAnInterruptedRunWithoutRepeatingRounds(t *testing.T) {
	dir := t.TempDir()
	failing := &fakeLLM{model: "fake", gaps: true, failAnalysisAt: 2}
	if _, err := Run(
		context.Background(),
		"what is rope",
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 2, Handoff: false},
		failing,
	); err == nil {
		t.Fatal("expected the second analysis round to fail")
	}

	// Depth 2 is already satisfied by the checkpoint (round 1 analysis saved),
	// so resume goes straight to writing: no planner, scouts, or analysis.
	recovered := &fakeLLM{model: "fake", gaps: true}
	result, err := Resume(
		context.Background(),
		RunConfig{OutputDir: dir, Sources: []string{}, MaxPerSource: 1, Depth: 2, Handoff: false},
		recovered,
	)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.analyses != 1 || result.Rounds != 2 {
		t.Fatalf("resume should run only the unfinished round: %d analyses, %d rounds",
			recovered.analyses, result.Rounds)
	}
	for _, system := range recovered.systems {
		// The follow-up prompt also says "planning stage"; only the initial
		// planner takes the instruction itself.
		if system == PlannerSystem {
			t.Fatal("resume must not re-run the planner")
		}
	}
	if result.Paper == "" || !exists(dir, "paper.md") {
		t.Fatal("resume should finish the deliverables")
	}
}

func TestResumeRequiresCheckpoint(t *testing.T) {
	dir := t.TempDir()
	_, err := Resume(
		context.Background(),
		RunConfig{OutputDir: dir, Depth: 1},
		&fakeLLM{model: "fake"},
	)
	if err == nil || !strings.Contains(err.Error(), "state.json") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestSaveProgressWithoutAnalysisWritesCorpusAndPlan(t *testing.T) {
	dir := t.TempDir()
	report := &ScoutReport{Store: evidence.New(nil), PerSource: map[string]int{}}
	plan := records.ResearchPlan{
		Instruction:  "rope",
		SubQuestions: []records.SubQuestion{{ID: "Q1", Question: "what is rope"}},
	}
	if err := saveProgress(RunConfig{OutputDir: dir}, report, nil, plan, nil); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"evidence.json", "papers.json", "plan.json"} {
		if !exists(dir, name) {
			t.Fatalf("missing checkpoint artifact %s", name)
		}
	}
	if exists(dir, "analysis.json") {
		t.Fatal("no analysis should be written before one exists")
	}
}

func TestHasLeads(t *testing.T) {
	if HasLeads(map[string]any{}) {
		t.Fatal("empty analysis has no leads")
	}
	if !HasLeads(map[string]any{"gaps": []any{"missing benchmark"}}) {
		t.Fatal("gaps are leads")
	}
	if !HasLeads(map[string]any{"contradictions": []any{"conflicting result"}}) {
		t.Fatal("contradictions are leads")
	}
}

func TestPlanJSONPreservesFieldOrder(t *testing.T) {
	text, err := PlanJSON(records.ResearchPlan{
		Instruction:     "rope",
		SubQuestions:    []records.SubQuestion{{ID: "Q1", Question: "what is rope"}},
		SuccessCriteria: []string{"cite evidence"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(text, "{\n  \"instruction\": \"rope\",\n  \"sub_questions\": [") {
		t.Fatalf("unexpected plan JSON:\n%s", text)
	}
}

func TestUniqueRunDirAvoidsOverwritingRuns(t *testing.T) {
	base := filepath.Join(t.TempDir(), "runs")
	if got := UniqueRunDir(base); got != base {
		t.Fatalf("missing dir should be used as-is, got %q", got)
	}
	if err := os.MkdirAll(base, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := UniqueRunDir(base); got != base {
		t.Fatalf("empty dir should be reused, got %q", got)
	}
	if err := os.WriteFile(filepath.Join(base, "paper.md"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := UniqueRunDir(base); got != base+"-2" {
		t.Fatalf("non-empty dir should shift to -2, got %q", got)
	}
	if err := os.MkdirAll(base+"-2", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(base+"-2", "paper.md"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := UniqueRunDir(base); got != base+"-3" {
		t.Fatalf("second occupied sibling should shift to -3, got %q", got)
	}
}
