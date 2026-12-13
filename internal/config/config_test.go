package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// isolate prevents the developer's real user config from leaking into tests.
func isolate(t *testing.T) {
	t.Helper()
	t.Setenv("APPDATA", t.TempDir())
}

func TestDefaults(t *testing.T) {
	settings := Default()
	if settings.Depth != 1 || settings.MaxPerSource != 3 || settings.MaxPapers != 8 {
		t.Fatalf("unexpected defaults: %#v", settings)
	}
	if len(settings.Sources) != len(AllSources) {
		t.Fatalf("unexpected sources: %#v", settings.Sources)
	}
}

func TestLayersPrecedence(t *testing.T) {
	isolate(t)
	dir := t.TempDir()
	project := filepath.Join(dir, "trawl.toml")
	if err := os.WriteFile(project, []byte("[research]\ndepth = 2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	explicit := filepath.Join(dir, "explicit.toml")
	if err := os.WriteFile(explicit, []byte("depth = 3\nmax_per_source = 5\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	settings, err := Load(LoadOptions{
		Preset:     "quick",
		ConfigPath: explicit,
		Cwd:        dir,
		CLI:        map[string]any{"max_per_source": 9},
	})
	if err != nil {
		t.Fatal(err)
	}
	if settings.Depth != 3 {
		t.Fatalf("explicit config should outrank trawl.toml, got depth %d", settings.Depth)
	}
	if settings.MaxPerSource != 9 {
		t.Fatalf("CLI should outrank everything, got %d", settings.MaxPerSource)
	}
	if settings.MaxSources != 40 {
		t.Fatalf("preset defaults should survive, got %d", settings.MaxSources)
	}
}

func TestTOMLSectionsFlattenAndDirMapsToOutput(t *testing.T) {
	isolate(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "trawl.toml")
	content := "[research]\nsources = [\"arxiv\"]\n[output]\ndir = \"runs/x\"\nhandoff = false\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	settings, err := Load(LoadOptions{ConfigPath: path, Cwd: dir})
	if err != nil {
		t.Fatal(err)
	}
	if settings.Output != "runs/x" {
		t.Fatalf("dir should map to output, got %q", settings.Output)
	}
	if settings.Handoff {
		t.Fatal("explicit handoff=false must override the default")
	}
	if len(settings.Sources) != 1 || settings.Sources[0] != "arxiv" {
		t.Fatalf("unexpected sources: %#v", settings.Sources)
	}
}

func TestTaskFileConfigLayer(t *testing.T) {
	isolate(t)
	dir := t.TempDir()
	task := filepath.Join(dir, "task.json")
	if err := os.WriteFile(task, []byte(`{"instruction":"rope","config":{"depth":3}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	settings, err := Load(LoadOptions{TaskFile: task, Cwd: dir})
	if err != nil {
		t.Fatal(err)
	}
	if settings.Depth != 3 {
		t.Fatalf("task config should apply, got depth %d", settings.Depth)
	}
	if TaskInstruction(task) != "rope" {
		t.Fatalf("unexpected instruction: %q", TaskInstruction(task))
	}
}

func TestResearchSettingsIgnoreEnvironment(t *testing.T) {
	isolate(t)
	t.Setenv("TRAWL_DEPTH", "4")
	t.Setenv("TRAWL_SOURCES", "arxiv")

	settings, err := Load(LoadOptions{Cwd: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if settings.Depth != 1 || len(settings.Sources) != len(AllSources) {
		t.Fatalf("research settings should not come from env: %#v", settings)
	}
}

func TestValidationRejectsOutOfRangeValues(t *testing.T) {
	isolate(t)
	if _, err := Load(LoadOptions{Cwd: t.TempDir(), CLI: map[string]any{"depth": 9}}); err == nil ||
		!strings.Contains(err.Error(), "depth must be between 1 and 5") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestPDFIsNotAScoutSource(t *testing.T) {
	isolate(t)
	_, err := Load(LoadOptions{
		Cwd: t.TempDir(), CLI: map[string]any{"sources": []string{"pdf"}},
	})
	if err == nil || !strings.Contains(err.Error(), "pdf is not a scout") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestUnknownPresetIsRejected(t *testing.T) {
	isolate(t)
	if _, err := Load(LoadOptions{Preset: "nope", Cwd: t.TempDir()}); err == nil {
		t.Fatal("unknown preset should fail")
	}
}

func TestDescribeShowsUnlimitedAndModel(t *testing.T) {
	text := Describe(Default())
	for _, want := range []string{"max sources    : unlimited", "recency        : any", "model          : (default) (auto)"} {
		if !strings.Contains(text, want) {
			t.Fatalf("describe missing %q:\n%s", want, text)
		}
	}
}

func TestWriteExampleRefusesToOverwrite(t *testing.T) {
	dir := t.TempDir()
	path, err := WriteExample(dir, false)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(path) != ProjectConfigName {
		t.Fatalf("unexpected path: %q", path)
	}
	if _, err := WriteExample(dir, false); err == nil {
		t.Fatal("second write should fail without force")
	}
	if _, err := WriteExample(dir, true); err != nil {
		t.Fatalf("force overwrite should succeed: %v", err)
	}
}
