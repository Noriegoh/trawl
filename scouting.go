// Scouting fan-out: run scouts over plan sub-questions and merge evidence.
package trawl

import (
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/records"
	"github.com/Noriegoh/trawl/internal/scouts"
)

// ScoutFunc is a source scout.
type ScoutFunc func(question string, ctx *scouts.Context) ([]*records.Evidence, error)

// ScoutRegistry maps source names to scouts.
var ScoutRegistry = map[string]ScoutFunc{
	"arxiv":            scouts.ArxivScout,
	"wikipedia":        scouts.WikipediaScout,
	"semantic_scholar": scouts.SemanticScholarScout,
	"github":           scouts.GitHubScout,
	"web":              scouts.WebScout,
}

// ScoutReport is the merged result of one scouting pass.
type ScoutReport struct {
	Store     *evidence.Store
	Errors    []string
	PerSource map[string]int
	Papers    []records.PaperDocument
}

// ScoutingOptions configures a scouting pass.
type ScoutingOptions struct {
	Enabled        []string // nil = every registered scout; empty = none
	MaxPerSource   int
	Workers        int
	MaxSources     int
	RecencyYears   int
	AllowedDomains []string
	ExcludeDomains []string
	MustInclude    []string
	Progress       ProgressFunc // optional; called from worker goroutines
}

// RunScouts runs every enabled scout for every sub-question and commits the
// results deterministically (job order, not network completion order).
func RunScouts(plan records.ResearchPlan, options ScoutingOptions) *ScoutReport {
	enabled := options.Enabled
	if enabled == nil {
		enabled = make([]string, 0, len(ScoutRegistry))
		for name := range ScoutRegistry {
			enabled = append(enabled, name)
		}
	}
	maxPerSource := options.MaxPerSource
	if maxPerSource == 0 {
		maxPerSource = 3
	}
	workers := options.Workers
	if workers == 0 {
		workers = 6
	}
	anchor := scouts.Keywords(plan.Instruction)
	ctx := &scouts.Context{
		MaxPerSource: maxPerSource,
		Anchor:       anchor,
		RecencyYears: options.RecencyYears,
	}
	store := evidence.New(
		nil,
		evidence.MaxSources(options.MaxSources),
		evidence.AllowedDomains(options.AllowedDomains),
		evidence.ExcludeDomains(options.ExcludeDomains),
	)
	report := &ScoutReport{Store: store, PerSource: map[string]int{}}

	// Trusted seeds are fetched directly (PDF URLs or pages) before searching.
	for _, seed := range options.MustInclude {
		seedSource(seed, anchor, ctx, store, report)
	}

	type job struct {
		name          string
		subQuestionID string
		question      string
		fn            ScoutFunc
	}
	var jobs []job
	for _, subQuestion := range plan.SubQuestions {
		lower := strings.ToLower(subQuestion.Question)
		onTopic := false
		for _, term := range anchor {
			if strings.Contains(lower, term) {
				onTopic = true
				break
			}
		}
		query := subQuestion.Question
		if !onTopic {
			query = fmt.Sprintf("%s (%s)", plan.Instruction, subQuestion.Question)
		}
		for _, name := range enabled {
			if fn, ok := ScoutRegistry[name]; ok {
				jobs = append(jobs, job{name, subQuestion.ID, query, fn})
			}
		}
	}

	type outcome struct {
		items  []*records.Evidence
		err    error
		errors []string
	}
	outcomes := make([]outcome, len(jobs))
	semaphore := make(chan struct{}, workers)
	var wait sync.WaitGroup
	var progressMu sync.Mutex
	var completed int64
	emit := func(event ProgressEvent) {
		if options.Progress == nil {
			return
		}
		progressMu.Lock()
		defer progressMu.Unlock()
		options.Progress(event)
	}
	for index := range jobs {
		wait.Add(1)
		go func(index int) {
			defer wait.Done()
			semaphore <- struct{}{}
			defer func() { <-semaphore }()
			current := jobs[index]
			emit(ProgressEvent{
				Stage: "scout", Message: fmt.Sprintf("start %s [%s]", current.name, current.subQuestionID),
			})
			jobCtx := *ctx // each scout gets its own error list (no data race)
			jobCtx.Errors = nil
			items, err := current.fn(current.question, &jobCtx)
			if err == nil && len(items) > maxPerSource {
				items = items[:maxPerSource]
			}
			outcomes[index] = outcome{items: items, err: err, errors: jobCtx.Errors}
			finished := atomic.AddInt64(&completed, 1)
			detail := fmt.Sprintf("%d evidence", len(items))
			if err != nil {
				detail = "error"
			}
			emit(ProgressEvent{
				Stage:   "scout",
				Current: int(finished),
				Total:   len(jobs),
				Message: fmt.Sprintf("%s [%s]: %s", current.name, current.subQuestionID, detail),
			})
		}(index)
	}
	wait.Wait()

	for index, current := range jobs {
		outcome := outcomes[index]
		if outcome.err != nil {
			report.Errors = append(report.Errors, fmt.Sprintf(
				"%s [%s]: %v", current.name, current.subQuestionID, outcome.err,
			))
			continue
		}
		report.Errors = append(report.Errors, outcome.errors...)
		added := 0
		for _, item := range outcome.items {
			if store.Add(item) {
				added++
			}
		}
		report.PerSource[current.name] += added
	}
	report.Errors = append(report.Errors, ctx.Errors...)
	return report
}

func seedSource(
	seed string,
	anchor []string,
	ctx *scouts.Context,
	store *evidence.Store,
	report *ScoutReport,
) {
	question := strings.Join(anchor, " ")
	var items []*records.Evidence
	var err error
	if strings.HasSuffix(strings.ToLower(seed), ".pdf") {
		items, err = scouts.PDFScoutURL(seed, question, ctx)
	} else {
		items, err = pageEvidence(seed, anchor, ctx)
	}
	if err != nil { // a bad seed must not kill the run
		report.Errors = append(report.Errors, fmt.Sprintf("seed %s: %v", seed, err))
		return
	}
	added := 0
	for _, item := range items {
		if store.Add(item) {
			added++
		}
	}
	report.PerSource["seed"] += added
}

func pageEvidence(
	rawURL string,
	anchor []string,
	ctx *scouts.Context,
) ([]*records.Evidence, error) {
	page, err := scouts.HTTPGet(rawURL, scouts.RequestOptions{Timeout: 60 * time.Second})
	if err != nil {
		return nil, err
	}
	text := scouts.StripHTML(string(page))
	if !scouts.IsRelevant(text, anchor) {
		return nil, nil
	}
	title := rawURL
	if trimmed := strings.TrimRight(rawURL, "/"); trimmed != "" {
		if index := strings.LastIndex(trimmed, "/"); index >= 0 {
			title = trimmed[index+1:]
		}
	}
	source := records.NewSource(rawURL, title, "web")
	topic := "general"
	if len(anchor) > 0 {
		topic = anchor[0]
	}
	out := []*records.Evidence{}
	for _, sentence := range scouts.TopSentences(text, anchor, ctx.MaxPerSource*2) {
		out = append(out, scouts.MakeEvidence(source, sentence, sentence, topic))
	}
	return out, nil
}
