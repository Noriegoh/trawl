package mcpserver

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	trawl "github.com/Noriegoh/trawl"
)

func waitForStatus(t *testing.T, manager *Manager, id, want string) JobSnapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		job, ok := manager.Get(id)
		if !ok {
			t.Fatalf("run %s disappeared", id)
		}
		if snapshot := job.Snapshot(0); snapshot.Status == want {
			return snapshot
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("run %s did not reach status %s", id, want)
	return JobSnapshot{}
}

func TestManagerRunsInBackgroundAndRecordsProgress(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	runner := func(
		_ context.Context, _ string, _ trawl.RunConfig, progress trawl.ProgressFunc,
	) (trawl.RunResult, error) {
		progress(trawl.ProgressEvent{Stage: "plan", Message: "Planning"})
		close(started)
		<-release
		return trawl.RunResult{
			Rounds: 1,
			Analysis: map[string]any{
				"research_proposal": map[string]any{"thesis": "candidate", "confidence": "low"},
			},
		}, nil
	}
	manager := NewManager(runner)
	job := manager.Start("instruction", trawl.RunConfig{OutputDir: t.TempDir()})
	<-started

	snapshot := job.Snapshot(10)
	if snapshot.Status != StatusRunning {
		t.Fatalf("expected running, got %q", snapshot.Status)
	}
	if len(snapshot.Events) != 1 || snapshot.Events[0].Message != "Planning" {
		t.Fatalf("unexpected events: %#v", snapshot.Events)
	}

	close(release)
	done := waitForStatus(t, manager, job.ID, StatusCompleted)
	if done.Result == nil || done.Result.Thesis != "candidate" {
		t.Fatalf("unexpected result: %#v", done.Result)
	}
}

func TestManagerRecordsFailure(t *testing.T) {
	runner := func(
		_ context.Context, _ string, _ trawl.RunConfig, _ trawl.ProgressFunc,
	) (trawl.RunResult, error) {
		return trawl.RunResult{}, errors.New("endpoint down")
	}
	manager := NewManager(runner)
	job := manager.Start("instruction", trawl.RunConfig{OutputDir: t.TempDir()})

	snapshot := waitForStatus(t, manager, job.ID, StatusFailed)
	if !strings.Contains(snapshot.Error, "endpoint down") {
		t.Fatalf("unexpected error: %q", snapshot.Error)
	}
}

func TestManagerCancel(t *testing.T) {
	runner := func(
		ctx context.Context, _ string, _ trawl.RunConfig, _ trawl.ProgressFunc,
	) (trawl.RunResult, error) {
		<-ctx.Done()
		return trawl.RunResult{}, ctx.Err()
	}
	manager := NewManager(runner)
	job := manager.Start("instruction", trawl.RunConfig{OutputDir: t.TempDir()})
	if !manager.Cancel(job.ID) {
		t.Fatal("cancel should find the run")
	}
	waitForStatus(t, manager, job.ID, StatusCancelled)
	if manager.Cancel("missing") {
		t.Fatal("cancel should report unknown runs")
	}
}

func TestManagerListsNewestFirst(t *testing.T) {
	runner := func(
		_ context.Context, _ string, _ trawl.RunConfig, _ trawl.ProgressFunc,
	) (trawl.RunResult, error) {
		return trawl.RunResult{}, nil
	}
	manager := NewManager(runner)
	first := manager.Start("one", trawl.RunConfig{OutputDir: t.TempDir()})
	second := manager.Start("two", trawl.RunConfig{OutputDir: t.TempDir()})
	waitForStatus(t, manager, first.ID, StatusCompleted)
	waitForStatus(t, manager, second.ID, StatusCompleted)

	runs := manager.List()
	if len(runs) != 2 || runs[0].RunID != second.ID || runs[1].RunID != first.ID {
		t.Fatalf("unexpected order: %#v", runs)
	}
}

func TestServerExposesTools(t *testing.T) {
	ctx := context.Background()
	server := New("test")
	serverTransport, clientTransport := mcp.NewInMemoryTransports()
	serverSession, err := server.Connect(ctx, serverTransport, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer serverSession.Close()
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client"}, nil)
	clientSession, err := client.Connect(ctx, clientTransport, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer clientSession.Close()

	tools, err := clientSession.ListTools(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, tool := range tools.Tools {
		names[tool.Name] = true
	}
	for _, want := range []string{
		"trawl_research_start", "trawl_research_status", "trawl_research_result",
		"trawl_research_cancel", "trawl_handoff", "trawl_adoption_report",
		"trawl_inspect_run", "trawl_scouts", "trawl_doctor",
	} {
		if !names[want] {
			t.Fatalf("missing tool %q; got %#v", want, names)
		}
	}

	result, err := clientSession.CallTool(ctx, &mcp.CallToolParams{Name: "trawl_scouts"})
	if err != nil {
		t.Fatal(err)
	}
	if result.IsError || !strings.Contains(resultText(result), "semantic_scholar") {
		t.Fatalf("unexpected scouts result: %#v", result)
	}
}

func resultText(result *mcp.CallToolResult) string {
	var text strings.Builder
	for _, content := range result.Content {
		if entry, ok := content.(*mcp.TextContent); ok {
			text.WriteString(entry.Text)
		}
	}
	return text.String()
}
