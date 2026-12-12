package config

import (
	"os"
	"path/filepath"
	"testing"
)

func writeDotEnv(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadDotEnvSetsValues(t *testing.T) {
	for _, name := range []string{"DOTENV_PLAIN", "DOTENV_EXPORTED", "DOTENV_DOUBLE", "DOTENV_SINGLE", "DOTENV_COMMENTED"} {
		t.Setenv(name, "")
		os.Unsetenv(name)
	}
	path := writeDotEnv(t, "\ufeff# comment\n\nDOTENV_PLAIN=value\n"+
		"export DOTENV_EXPORTED=exported\n"+
		"DOTENV_DOUBLE=\"line1\\nline2\"\n"+
		"DOTENV_SINGLE='single value'\n"+
		"DOTENV_COMMENTED=kept # dropped\n"+
		"malformed line\n")

	if err := LoadDotEnv(path); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"DOTENV_PLAIN":     "value",
		"DOTENV_EXPORTED":  "exported",
		"DOTENV_DOUBLE":    "line1\nline2",
		"DOTENV_SINGLE":    "single value",
		"DOTENV_COMMENTED": "kept",
	}
	for name, expected := range want {
		if got := os.Getenv(name); got != expected {
			t.Fatalf("%s = %q, want %q", name, got, expected)
		}
	}
}

func TestLoadDotEnvDoesNotOverrideExistingEnvironment(t *testing.T) {
	t.Setenv("DOTENV_EXISTING", "from-env")
	path := writeDotEnv(t, "DOTENV_EXISTING=from-file\n")

	if err := LoadDotEnv(path); err != nil {
		t.Fatal(err)
	}
	if got := os.Getenv("DOTENV_EXISTING"); got != "from-env" {
		t.Fatalf("existing environment variable was overridden: %q", got)
	}
}

func TestLoadDotEnvMissingFileIsNotAnError(t *testing.T) {
	if err := LoadDotEnv(filepath.Join(t.TempDir(), "absent.env")); err != nil {
		t.Fatalf("missing .env should be ignored: %v", err)
	}
}
