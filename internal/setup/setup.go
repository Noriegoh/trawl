// Package setup installs trawl for the current user: it copies the binary to
// a user bin directory, optionally adds that directory to PATH, and stores
// model credentials in a user-scoped .env.
package setup

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/Noriegoh/trawl/internal/config"
)

// PATH options accepted by the CLI.
const (
	PathUser = "user"
	PathSkip = "skip"
)

// UserBinDir is the per-user install location for the trawl binary.
func UserBinDir() (string, error) {
	if runtime.GOOS == "windows" {
		if local := os.Getenv("LOCALAPPDATA"); local != "" {
			return filepath.Join(local, "trawl", "bin"), nil
		}
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".local", "bin"), nil
}

// InstallBinary copies the running executable into binDir. It returns the
// installed path and whether a copy happened (false when already installed).
func InstallBinary(binDir string) (string, bool, error) {
	executable, err := os.Executable()
	if err != nil {
		return "", false, err
	}
	executable, err = filepath.Abs(executable)
	if err != nil {
		return "", false, err
	}
	target := filepath.Join(binDir, filepath.Base(executable))
	if source, err := os.Stat(executable); err == nil {
		if existing, err := os.Stat(target); err == nil && os.SameFile(source, existing) {
			return target, false, nil
		}
	}
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		return "", false, err
	}
	data, err := os.ReadFile(executable)
	if err != nil {
		return "", false, err
	}
	if existing, err := os.ReadFile(target); err == nil && bytes.Equal(existing, data) {
		return target, false, nil
	}
	if err := os.WriteFile(target, data, 0o755); err != nil {
		return "", false, fmt.Errorf("copy binary to %s: %w", target, err)
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(target, 0o755); err != nil {
			return "", false, err
		}
	}
	return target, true, nil
}

// PersonalSkillDir is the per-user Copilot skill directory for trawl.
func PersonalSkillDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".copilot", "skills", "trawl"), nil
}

// InstallSkill writes SKILL.md into directory, skipping identical content.
func InstallSkill(directory string, content []byte) (string, bool, error) {
	if directory == "" {
		return "", false, fmt.Errorf("no skill directory is available")
	}
	target := filepath.Join(directory, "SKILL.md")
	if existing, err := os.ReadFile(target); err == nil && bytes.Equal(existing, content) {
		return target, false, nil
	}
	if err := os.MkdirAll(directory, 0o755); err != nil {
		return "", false, err
	}
	if err := os.WriteFile(target, content, 0o644); err != nil {
		return "", false, err
	}
	return target, true, nil
}

// AgentBrowserPath reports the optional agent-browser CLI, if installed.
func AgentBrowserPath() (string, error) {
	return exec.LookPath("agent-browser")
}

// AgentBrowserInstallCommands suggests how to install agent-browser with the
// package manager available on this machine.
func AgentBrowserInstallCommands() []string {
	if _, err := exec.LookPath("npm"); err == nil {
		return []string{"npm install -g agent-browser", "agent-browser install"}
	}
	if _, err := exec.LookPath("brew"); err == nil {
		return []string{"brew install agent-browser", "agent-browser install"}
	}
	return []string{"See https://agent-browser.dev/installation"}
}

// EnvValues are the model and scout credentials saved by setup.
type EnvValues struct {
	BaseURL         string
	APIKey          string
	TavilyKey       string
	GitHubToken     string
	SemanticScholar string
}

// WriteEnvFile stores credentials with owner-only permissions. Optional keys
// are omitted when empty.
func WriteEnvFile(path string, values EnvValues) error {
	if path == "" {
		return fmt.Errorf("no user config directory is available")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	lines := []string{
		"# trawl credentials (written by `trawl setup`)",
		"TRAWL_LLM_BASE_URL=" + config.QuoteDotEnvValue(values.BaseURL),
		"TRAWL_LLM_API_KEY=" + config.QuoteDotEnvValue(values.APIKey),
	}
	optional := []struct {
		name    string
		value   string
		comment string
	}{
		{"TAVILY_API_KEY", values.TavilyKey, "# optional: better web search (keyless fallback exists)"},
		{"GITHUB_TOKEN", values.GitHubToken, "# optional: higher GitHub rate limits"},
		{"S2_API_KEY", values.SemanticScholar, "# optional: higher Semantic Scholar rate limits"},
	}
	for _, entry := range optional {
		if entry.value == "" {
			continue
		}
		lines = append(lines, entry.comment, entry.name+"="+config.QuoteDotEnvValue(entry.value))
	}
	return os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600)
}
