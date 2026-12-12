package mcpserver

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"sync"
	"time"

	trawl "github.com/Noriegoh/trawl"
	"github.com/Noriegoh/trawl/internal/records"
)

// maxRecordedEvents bounds memory for a very chatty run.
const maxRecordedEvents = 500

// Runner executes one research run. It is injectable for tests.
type Runner func(
	ctx context.Context,
	instruction string,
	config trawl.RunConfig,
	progress trawl.ProgressFunc,
) (trawl.RunResult, error)

// Job statuses.
const (
	StatusRunning   = "running"
	StatusCompleted = "completed"
	StatusFailed    = "failed"
	StatusCancelled = "cancelled"
)

// Artifact is one output file of a run.
type Artifact struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
}

// ResultSummary is the compact, agent-readable outcome of a run.
type ResultSummary struct {
	OutputDir       string             `json:"output_dir"`
	Rounds          int                `json:"rounds"`
	Evidence        int                `json:"evidence"`
	Sources         int                `json:"sources"`
	Papers          int                `json:"papers"`
	Decisions       []records.Decision `json:"decisions"`
	Problems        []string           `json:"problems"`
	Thesis          string             `json:"thesis,omitempty"`
	Confidence      string             `json:"confidence,omitempty"`
	HandoffPath     string             `json:"handoff_path,omitempty"`
	DesignBriefPath string             `json:"design_brief_path,omitempty"`
	Artifacts       []Artifact         `json:"artifacts"`
}

// JobSnapshot is a race-free copy of a job's state.
type JobSnapshot struct {
	RunID       string                `json:"run_id"`
	Instruction string                `json:"instruction"`
	Status      string                `json:"status"`
	OutputDir   string                `json:"output_dir"`
	StartedAt   string                `json:"started_at"`
	FinishedAt  string                `json:"finished_at,omitempty"`
	Error       string                `json:"error,omitempty"`
	LastEvent   string                `json:"last_event,omitempty"`
	Events      []trawl.ProgressEvent `json:"events,omitempty"`
	Result      *ResultSummary        `json:"result,omitempty"`
}

// Job is one background research run.
type Job struct {
	ID          string
	Instruction string
	OutputDir   string
	StartedAt   time.Time
	cancel      context.CancelFunc

	mu         sync.Mutex
	status     string
	events     []trawl.ProgressEvent
	result     *trawl.RunResult
	err        error
	finishedAt time.Time
}

func (j *Job) record(event trawl.ProgressEvent) {
	j.mu.Lock()
	defer j.mu.Unlock()
	if len(j.events) >= maxRecordedEvents {
		j.events = j.events[1:]
	}
	j.events = append(j.events, event)
}

func (j *Job) finish(result trawl.RunResult, err error) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.finishedAt = time.Now().UTC()
	switch {
	case err != nil && errors.Is(err, context.Canceled):
		j.status = StatusCancelled
		j.err = err
	case err != nil:
		j.status = StatusFailed
		j.err = err
	default:
		j.status = StatusCompleted
		j.result = &result
	}
}

// Snapshot copies the job state; tail limits the returned progress events
// (0 keeps them all).
func (j *Job) Snapshot(tail int) JobSnapshot {
	j.mu.Lock()
	defer j.mu.Unlock()
	snapshot := JobSnapshot{
		RunID:       j.ID,
		Instruction: j.Instruction,
		Status:      j.status,
		OutputDir:   j.OutputDir,
		StartedAt:   j.StartedAt.Format(time.RFC3339),
	}
	if !j.finishedAt.IsZero() {
		snapshot.FinishedAt = j.finishedAt.Format(time.RFC3339)
	}
	if j.err != nil {
		snapshot.Error = j.err.Error()
	}
	events := j.events
	if tail > 0 && len(events) > tail {
		events = events[len(events)-tail:]
	}
	snapshot.Events = append([]trawl.ProgressEvent{}, events...)
	if len(j.events) > 0 {
		snapshot.LastEvent = j.events[len(j.events)-1].Message
	}
	if j.result != nil {
		snapshot.Result = summarize(*j.result, j.OutputDir)
	}
	return snapshot
}

// Manager owns the in-process background jobs of one MCP server session.
type Manager struct {
	mu      sync.Mutex
	jobs    map[string]*Job
	order   []string
	runner  Runner
	counter int
}

// NewManager builds a job manager. A nil runner uses trawl.Run.
func NewManager(runner Runner) *Manager {
	if runner == nil {
		runner = func(
			ctx context.Context,
			instruction string,
			config trawl.RunConfig,
			progress trawl.ProgressFunc,
		) (trawl.RunResult, error) {
			config.Progress = progress
			return trawl.Run(ctx, instruction, config, nil)
		}
	}
	return &Manager{jobs: map[string]*Job{}, runner: runner}
}

// Start launches a run in the background and returns immediately.
func (m *Manager) Start(instruction string, config trawl.RunConfig) *Job {
	ctx, cancel := context.WithCancel(context.Background())
	m.mu.Lock()
	m.counter++
	id := fmt.Sprintf("run-%s-%d", time.Now().UTC().Format("20060102T150405"), m.counter)
	job := &Job{
		ID:          id,
		Instruction: instruction,
		OutputDir:   config.OutputDir,
		StartedAt:   time.Now().UTC(),
		cancel:      cancel,
		status:      StatusRunning,
		events:      []trawl.ProgressEvent{},
	}
	m.jobs[id] = job
	m.order = append(m.order, id)
	m.mu.Unlock()

	go func() {
		result, err := m.runner(ctx, instruction, config, job.record)
		job.finish(result, err)
	}()
	return job
}

// Get resolves a run ID.
func (m *Manager) Get(id string) (*Job, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	job, ok := m.jobs[id]
	return job, ok
}

// List returns snapshots of every job, newest first.
func (m *Manager) List() []JobSnapshot {
	m.mu.Lock()
	ids := append([]string{}, m.order...)
	jobs := m.jobs
	m.mu.Unlock()
	out := make([]JobSnapshot, 0, len(ids))
	for index := len(ids) - 1; index >= 0; index-- {
		out = append(out, jobs[ids[index]].Snapshot(3))
	}
	return out
}

// Cancel stops a running job. It reports false for unknown run IDs.
func (m *Manager) Cancel(id string) bool {
	job, ok := m.Get(id)
	if !ok {
		return false
	}
	job.cancel()
	return true
}

func summarize(result trawl.RunResult, outputDir string) *ResultSummary {
	summary := &ResultSummary{
		OutputDir:       outputDir,
		Rounds:          result.Rounds,
		Papers:          len(result.Papers),
		Decisions:       result.Decisions,
		Problems:        result.Problems,
		HandoffPath:     result.HandoffPath,
		DesignBriefPath: result.DesignBriefPath,
		Artifacts:       listArtifacts(outputDir),
	}
	if result.Scout != nil && result.Scout.Store != nil {
		summary.Evidence = result.Scout.Store.Len()
		summary.Sources = result.Scout.Store.SourceCount()
	}
	if summary.Decisions == nil {
		summary.Decisions = []records.Decision{}
	}
	if summary.Problems == nil {
		summary.Problems = []string{}
	}
	if proposal, ok := result.Analysis["research_proposal"].(map[string]any); ok {
		summary.Thesis, _ = proposal["thesis"].(string)
		summary.Confidence, _ = proposal["confidence"].(string)
	}
	return summary
}

func listArtifacts(directory string) []Artifact {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return []Artifact{}
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
	out := []Artifact{}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		out = append(out, Artifact{Name: entry.Name(), Bytes: info.Size()})
	}
	return out
}
