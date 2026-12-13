//go:build !windows

package setup

import (
	"os"
	"path/filepath"
	"strings"
)

// AddToPath appends directory to the user's shell profile. The binary is
// installed per-user, so no machine-wide PATH entry is needed.
func AddToPath(directory string) (string, error) {
	rc := shellRCFile()
	existing, err := os.ReadFile(rc)
	if err != nil && !os.IsNotExist(err) {
		return "", err
	}
	if strings.Contains(string(existing), directory) {
		return directory + " is already referenced in " + rc, nil
	}
	line := "\nexport PATH=\"" + directory + ":$PATH\"\n"
	if filepath.Base(os.Getenv("SHELL")) == "fish" {
		line = "\nset -gx PATH " + directory + " $PATH\n"
	}
	file, err := os.OpenFile(rc, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if _, err := file.WriteString(line); err != nil {
		return "", err
	}
	return "added " + directory + " to PATH in " + rc + " (restart your shell)", nil
}

func shellRCFile() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ".profile"
	}
	switch filepath.Base(os.Getenv("SHELL")) {
	case "zsh":
		return filepath.Join(home, ".zshrc")
	case "bash":
		return filepath.Join(home, ".bashrc")
	case "fish":
		return filepath.Join(home, ".config", "fish", "config.fish")
	}
	return filepath.Join(home, ".profile")
}
