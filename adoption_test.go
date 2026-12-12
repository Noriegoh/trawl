package trawl

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Noriegoh/trawl/internal/llm"
)

type adoptionLLM struct {
	response string
	system   string
	user     string
}

func (f *adoptionLLM) Model() string { return "fake-adoption" }

func (f *adoptionLLM) Complete(
	_ context.Context, system, user string, _ llm.CompletionOptions,
) (string, error) {
	f.system, f.user = system, user
	return f.response, nil
}

func validAdoptionReport() map[string]any {
	return map[string]any{
		"summary": "Mostly adopted.",
		"components": []any{
			map[string]any{
				"name": "Flux solver", "status": "adopted",
				"rationale":               "Implemented in shaders/flux.wgsl.",
				"implementation_evidence": []any{"shaders/flux.wgsl: flux"},
				"proposal_evidence_ids":   []any{"E1234567890"},
			},
			map[string]any{
				"name": "Particle core", "status": "partial",
				"rationale":               "Only a grid solver exists.",
				"implementation_evidence": []any{"js/sim.js: grid"},
				"proposal_evidence_ids":   []any{},
			},
		},
		"design_choices": []any{
			map[string]any{"choice": "Use PBF", "followed": "no", "rationale": "Chose virtual pipes."},
		},
		"hypotheses_tested":       []any{"Mass conservation"},
		"gaps":                    []any{"No GPU benchmark"},
		"next_research_questions": []any{"Which solver is stable at 256x256?"},
	}
}

func TestCollectImplementationFilesSkipsHeavyDirectoriesAndBinaryFiles(t *testing.T) {
	dir := t.TempDir()
	write := func(relative string, content []byte) {
		path := filepath.Join(dir, relative)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, content, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("README.md", []byte("# Implementation"))
	write("src/main.js", []byte("const x = 1;"))
	// Any language is accepted; only content decides.
	write("src/solver.rs", []byte("fn main() {}"))
	write("Makefile", []byte("all:\n\tgo build ./...\n"))
	write("node_modules/pkg/huge.js", []byte("ignored"))
	write("assets/image.png", []byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01})

	text, files, err := CollectImplementationFiles(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(text, "node_modules") || strings.Contains(text, "image.png") {
		t.Fatalf("unexpected files in review text:\n%s", text)
	}
	for _, want := range []string{"### README.md", "### src/main.js", "### src/solver.rs", "### Makefile"} {
		if !strings.Contains(text, want) {
			t.Fatalf("review text missing %q:\n%s", want, text)
		}
	}
	if len(files) != 4 {
		t.Fatalf("expected 4 files, got %#v", files)
	}
}

func TestCollectImplementationFilesCapsTotalChars(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "big.md"), []byte(strings.Repeat("x", 500)), 0o644); err != nil {
		t.Fatal(err)
	}
	text, files, err := CollectImplementationFiles(dir, 50)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "[truncated]") {
		t.Fatalf("expected a truncation marker:\n%s", text)
	}
	if len(files) != 1 || files[0].Chars > 50 {
		t.Fatalf("unexpected files: %#v", files)
	}
}

func TestReviewAdoptionValidatesAndScores(t *testing.T) {
	response, err := json.Marshal(validAdoptionReport())
	if err != nil {
		t.Fatal(err)
	}
	client := &adoptionLLM{response: string(response)}

	report, err := ReviewAdoption(
		context.Background(), "# Design brief\nUse PBF.", "### README.md\nvirtual pipes", client,
	)
	if err != nil {
		t.Fatal(err)
	}
	if score := InfluenceScore(report); score != 0.75 {
		t.Fatalf("expected influence 0.75, got %v", score)
	}
	if !strings.Contains(client.system, "auditing") {
		t.Fatalf("unexpected system prompt: %q", client.system)
	}
	if !strings.Contains(client.user, "### README.md") {
		t.Fatalf("implementation text was not sent: %q", client.user)
	}
}

func TestReviewAdoptionRejectsIncompleteReport(t *testing.T) {
	client := &adoptionLLM{response: `{"summary":"x","components":[]}`}
	_, err := ReviewAdoption(context.Background(), "brief", "impl", client)
	var adoptionErr *AdoptionError
	if !errors.As(err, &adoptionErr) {
		t.Fatalf("expected AdoptionError, got %v", err)
	}
}

func TestSaveAdoptionWritesJSONAndMarkdown(t *testing.T) {
	dir := t.TempDir()
	if err := SaveAdoption(dir, validAdoptionReport()); err != nil {
		t.Fatal(err)
	}
	if !exists(dir, "adoption.json") || !exists(dir, "adoption.md") {
		t.Fatal("adoption artifacts were not written")
	}
	markdown := readFile(t, dir, "adoption.md")
	for _, want := range []string{"# Adoption report", "**Influence score:** 0.75", "Flux solver", "next research questions"} {
		if !strings.Contains(markdown, want) {
			t.Fatalf("adoption markdown missing %q:\n%s", want, markdown)
		}
	}
}
