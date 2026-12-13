package cli

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/spf13/cobra"

	trawl "github.com/Noriegoh/trawl"
	"github.com/Noriegoh/trawl/internal/config"
	"github.com/Noriegoh/trawl/internal/setup"
)

type setupFlags struct {
	binDir      string
	path        string
	baseURL     string
	apiKey      string
	tavilyKey   string
	githubToken string
	s2Key       string
	skill       string
	skillDir    string
	noCopy      bool
}

func newSetupCommand() *cobra.Command {
	flags := &setupFlags{}
	cmd := &cobra.Command{
		Use:   "setup",
		Short: "Install trawl for this user: binary on PATH and model credentials",
		Long: "Copies the trawl binary to a user bin directory, optionally adds it to PATH, " +
			"and saves the model API URL and key to a user-scoped .env. Safe to re-run to " +
			"update the URL or key.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runSetup(cmd, flags)
		},
	}
	cmd.Flags().StringVar(&flags.binDir, "bin-dir", "",
		"Install directory for the binary (default: user bin directory).")
	cmd.Flags().StringVar(&flags.path, "path", "prompt",
		"PATH update: prompt, user, or skip.")
	cmd.Flags().StringVar(&flags.baseURL, "base-url", "",
		"Model API base URL to save in the user .env.")
	cmd.Flags().StringVar(&flags.apiKey, "api-key", "",
		"Model API key to save in the user .env.")
	cmd.Flags().StringVar(&flags.tavilyKey, "tavily-key", "",
		"Optional Tavily key for the web scout.")
	cmd.Flags().StringVar(&flags.githubToken, "github-token", "",
		"Optional GitHub token for higher rate limits.")
	cmd.Flags().StringVar(&flags.s2Key, "s2-key", "",
		"Optional Semantic Scholar API key.")
	cmd.Flags().StringVar(&flags.skill, "skill", "prompt",
		"Agent skill install: prompt, install, or skip.")
	cmd.Flags().StringVar(&flags.skillDir, "skill-dir", "",
		"Skill directory (default: ~/.copilot/skills/trawl).")
	cmd.Flags().BoolVar(&flags.noCopy, "no-copy", false,
		"Do not copy the binary to the install directory.")
	return cmd
}

func runSetup(cmd *cobra.Command, flags *setupFlags) error {
	in := bufio.NewReader(cmd.InOrStdin())
	out := cmd.OutOrStdout()
	fmt.Fprintln(out, "trawl setup")
	fmt.Fprintln(out, "-----------")

	binDir := flags.binDir
	if binDir == "" {
		dir, err := setup.UserBinDir()
		if err != nil {
			return err
		}
		binDir = dir
	}
	if !flags.noCopy {
		target, copied, err := setup.InstallBinary(binDir)
		if err != nil {
			return err
		}
		if copied {
			fmt.Fprintf(out, "binary  : installed %s\n", target)
		} else {
			fmt.Fprintf(out, "binary  : already installed at %s\n", target)
		}
	}

	scope := flags.path
	if scope == "" || scope == "prompt" {
		answer, ok := ask(in, out,
			fmt.Sprintf("Add %s to your user PATH? [y/n] (default y): ", binDir), "y")
		if !ok {
			scope = setup.PathSkip
			fmt.Fprintln(out, "PATH    : no input; unchanged (pass --path user to set it)")
		} else {
			switch strings.ToLower(answer) {
			case "n", "no", "skip":
				scope = setup.PathSkip
			default:
				scope = setup.PathUser
			}
		}
	}
	if scope != setup.PathSkip {
		switch scope {
		case setup.PathUser:
			message, err := setup.AddToPath(binDir)
			if err != nil {
				fmt.Fprintf(out, "PATH    : %v\n", err)
			} else {
				fmt.Fprintf(out, "PATH    : %s\n", message)
			}
		default:
			return fmt.Errorf("--path must be prompt, user, or skip")
		}
	}

	envPath := config.UserEnvPath()
	existing, err := config.ReadDotEnv(envPath)
	if err != nil {
		return err
	}
	baseURL := firstNonEmpty(flags.baseURL, os.Getenv("TRAWL_LLM_BASE_URL"),
		existing["TRAWL_LLM_BASE_URL"], "https://api.subq.ai/v1/")
	apiKey := firstNonEmpty(flags.apiKey, os.Getenv("TRAWL_LLM_API_KEY"),
		existing["TRAWL_LLM_API_KEY"])

	tavilyKey := firstNonEmpty(flags.tavilyKey, os.Getenv("TAVILY_API_KEY"), existing["TAVILY_API_KEY"])
	githubToken := firstNonEmpty(flags.githubToken, os.Getenv("GITHUB_TOKEN"), existing["GITHUB_TOKEN"])
	s2Key := firstNonEmpty(flags.s2Key, os.Getenv("S2_API_KEY"), existing["S2_API_KEY"])

	if flags.baseURL == "" {
		baseURL, _ = ask(in, out, fmt.Sprintf("Model API base URL [%s]: ", baseURL), baseURL)
	}
	apiKey = promptSecret(in, out, flags.apiKey, "Model API key", apiKey)
	tavilyKey = promptSecret(in, out, flags.tavilyKey, "Tavily API key (web scout, optional)", tavilyKey)
	githubToken = promptSecret(in, out, flags.githubToken, "GitHub token (optional)", githubToken)
	s2Key = promptSecret(in, out, flags.s2Key, "Semantic Scholar API key (optional)", s2Key)

	if apiKey == "" {
		fmt.Fprintln(out, "credentials: no model API key given; nothing written")
	} else if err := setup.WriteEnvFile(envPath, setup.EnvValues{
		BaseURL:         baseURL,
		APIKey:          apiKey,
		TavilyKey:       tavilyKey,
		GitHubToken:     githubToken,
		SemanticScholar: s2Key,
	}); err != nil {
		return err
	} else {
		fmt.Fprintf(out, "credentials: saved to %s\n", envPath)
		_ = os.Setenv("TRAWL_LLM_BASE_URL", baseURL)
		_ = os.Setenv("TRAWL_LLM_API_KEY", apiKey)
	}

	if path, err := setup.AgentBrowserPath(); err == nil {
		fmt.Fprintf(out, "browser : agent-browser found at %s\n", path)
	} else {
		answer, ok := ask(in, out,
			"agent-browser is not installed (optional, improves JS-heavy pages). "+
				"Show install instructions? [y/N]: ", "n")
		if ok && strings.EqualFold(answer, "y") {
			fmt.Fprintln(out, "browser : run:")
			for _, command := range setup.AgentBrowserInstallCommands() {
				fmt.Fprintln(out, "          "+command)
			}
		}
	}

	skillAction := flags.skill
	if skillAction == "" || skillAction == "prompt" {
		answer, ok := ask(in, out, "Install the trawl agent skill for Copilot? [Y/n]: ", "y")
		if !ok || strings.EqualFold(answer, "n") || strings.EqualFold(answer, "no") {
			skillAction = "skip"
		} else {
			skillAction = "install"
		}
	}
	switch skillAction {
	case "install":
		directory := flags.skillDir
		if directory == "" {
			dir, err := setup.PersonalSkillDir()
			if err != nil {
				return err
			}
			directory = dir
		}
		target, changed, err := setup.InstallSkill(directory, []byte(trawl.SkillMarkdown))
		if err != nil {
			fmt.Fprintf(out, "skill   : %v\n", err)
		} else if changed {
			fmt.Fprintf(out, "skill   : installed %s\n", target)
		} else {
			fmt.Fprintf(out, "skill   : up to date at %s\n", target)
		}
	case "skip":
	default:
		return fmt.Errorf("--skill must be prompt, install, or skip")
	}

	fmt.Fprintln(out)
	runDoctor(out)
	return nil
}

// promptSecret asks for an optional secret. A blank answer keeps current, and
// an explicit flag value skips the prompt.
func promptSecret(in *bufio.Reader, out io.Writer, flagValue, label, current string) string {
	if flagValue != "" {
		return flagValue
	}
	prompt := label + ": "
	if current != "" {
		prompt = label + " (leave blank to keep the saved value): "
	}
	answer, _ := ask(in, out, prompt, "")
	if answer != "" {
		return answer
	}
	return current
}

// ask prints prompt and reads one line. ok is false on end of input.
func ask(in *bufio.Reader, out io.Writer, prompt, defaultValue string) (string, bool) {
	fmt.Fprint(out, prompt)
	line, err := in.ReadString('\n')
	if err != nil && line == "" {
		fmt.Fprintln(out)
		return defaultValue, false
	}
	answer := strings.TrimSpace(line)
	if answer == "" {
		return defaultValue, true
	}
	return answer, true
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if value != "" {
			return value
		}
	}
	return ""
}
