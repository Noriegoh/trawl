package setup

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/Noriegoh/trawl/internal/config"
)

func TestWriteEnvFileRoundTrips(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nested", ".env")
	key := "sk-\"weird\\key\nsecond line"
	if err := WriteEnvFile(path, EnvValues{
		BaseURL: "https://example.test/v1", APIKey: key, TavilyKey: "tvly-test",
	}); err != nil {
		t.Fatal(err)
	}
	values, err := config.ReadDotEnv(path)
	if err != nil {
		t.Fatal(err)
	}
	if values["TRAWL_LLM_BASE_URL"] != "https://example.test/v1" {
		t.Fatalf("unexpected base URL: %q", values["TRAWL_LLM_BASE_URL"])
	}
	if values["TRAWL_LLM_API_KEY"] != key {
		t.Fatalf("API key did not round-trip: %q", values["TRAWL_LLM_API_KEY"])
	}
	if values["TAVILY_API_KEY"] != "tvly-test" {
		t.Fatalf("optional key was not saved: %q", values["TAVILY_API_KEY"])
	}
	if _, ok := values["GITHUB_TOKEN"]; ok {
		t.Fatal("empty optional keys should be omitted")
	}
	if runtime.GOOS != "windows" {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0o600 {
			t.Fatalf("expected 0600, got %o", info.Mode().Perm())
		}
	}
}

func TestInstallBinaryIsIdempotent(t *testing.T) {
	dir := t.TempDir()
	target, copied, err := InstallBinary(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !copied {
		t.Fatal("first install should copy the binary")
	}
	if _, err := os.Stat(target); err != nil {
		t.Fatal(err)
	}
	again, copiedAgain, err := InstallBinary(dir)
	if err != nil {
		t.Fatal(err)
	}
	if copiedAgain || again != target {
		t.Fatalf("second install should be a no-op: %q %v", again, copiedAgain)
	}
}

func TestInstallSkillIsIdempotent(t *testing.T) {
	directory := filepath.Join(t.TempDir(), "skills", "trawl")
	content := []byte("---\nname: trawl\n---\ninstructions\n")
	target, changed, err := InstallSkill(directory, content)
	if err != nil {
		t.Fatal(err)
	}
	if !changed {
		t.Fatal("first install should write the skill")
	}
	if data, err := os.ReadFile(target); err != nil || string(data) != string(content) {
		t.Fatalf("unexpected skill content: %q %v", data, err)
	}
	again, changedAgain, err := InstallSkill(directory, content)
	if err != nil {
		t.Fatal(err)
	}
	if changedAgain || again != target {
		t.Fatalf("second install should be a no-op: %q %v", again, changedAgain)
	}
}

func TestAddToPathUnixAppendsOnce(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("unix shell profiles only")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SHELL", "/bin/bash")
	if _, err := AddToPath("/opt/trawl/bin"); err != nil {
		t.Fatal(err)
	}
	if _, err := AddToPath("/opt/trawl/bin"); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(home, ".bashrc"))
	if err != nil {
		t.Fatal(err)
	}
	if count := strings.Count(string(data), "/opt/trawl/bin"); count != 1 {
		t.Fatalf("expected one PATH entry, got %d:\n%s", count, data)
	}
}
