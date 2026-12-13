// Package cli implements the trawl command line interface.
package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"

	"github.com/spf13/cobra"

	trawl "github.com/Noriegoh/trawl"
	"github.com/Noriegoh/trawl/internal/config"
	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/mcpserver"
	"github.com/Noriegoh/trawl/internal/records"
)

// Version is the CLI version string. Release builds override it with
// -ldflags "-X github.com/Noriegoh/trawl/internal/cli.Version=<tag>".
var Version = "0.1.0-dev"

// New builds the root command tree.
func New() *cobra.Command {
	root := &cobra.Command{
		Use:           "trawl",
		Short:         "grounded AI research: scout, analyze, and write without slop",
		Version:       Version,
		SilenceUsage:  true,
		SilenceErrors: true, // main prints the error once
		PersistentPreRunE: func(cmd *cobra.Command, args []string) error {
			// Load .env once for every command; real environment variables win,
			// and a project .env outranks the user-scoped one written by setup.
			if err := config.LoadDotEnv(".env"); err != nil {
				return err
			}
			if path := config.UserEnvPath(); path != "" {
				return config.LoadDotEnv(path)
			}
			return nil
		},
	}
	root.AddCommand(newResearchCommand(), newDoctorCommand(), newInitCommand(),
		newScoutsCommand(), newHandoffCommand(), newMCPCommand(), newAdoptionCommand(),
		newSetupCommand())
	return root
}

// newAdoptionCommand measures how much an implementation adopted a proposal.
func newAdoptionCommand() *cobra.Command {
	var runDir, implementationDir, output string
	cmd := &cobra.Command{
		Use:   "adoption",
		Short: "Measure how much an implementation adopted a run's research proposal",
		RunE: func(cmd *cobra.Command, args []string) error {
			if runDir == "" || implementationDir == "" {
				return fmt.Errorf("--run and --impl are required")
			}
			data, err := os.ReadFile(filepath.Join(runDir, "analysis.json"))
			if err != nil {
				return err
			}
			var analysis map[string]any
			if err := json.Unmarshal(data, &analysis); err != nil {
				return fmt.Errorf("invalid analysis.json: %w", err)
			}
			implementation, files, err := trawl.CollectImplementationFiles(implementationDir, 0)
			if err != nil {
				return err
			}
			if strings.TrimSpace(implementation) == "" {
				return fmt.Errorf("no readable implementation files found in %s", implementationDir)
			}
			client, err := llm.GetClient("", "auto")
			if err != nil {
				return err
			}
			report, err := trawl.ReviewAdoption(
				cmd.Context(), trawl.DesignBrief(analysis), implementation, client,
			)
			if err != nil {
				return err
			}
			if output == "" {
				output = runDir
			}
			if err := trawl.SaveAdoption(output, report); err != nil {
				return err
			}
			fmt.Printf("influence     : %.2f\n", trawl.InfluenceScore(report))
			fmt.Printf("files reviewed: %d\n", len(files))
			fmt.Printf("wrote         : %s\n", filepath.Join(output, "adoption.json"))
			return nil
		},
	}
	cmd.Flags().StringVar(&runDir, "run", "", "Research run directory containing analysis.json.")
	cmd.Flags().StringVar(&implementationDir, "impl", "", "Implementation directory to audit.")
	cmd.Flags().StringVarP(&output, "output", "o", "", "Output directory (default: the run directory).")
	return cmd
}

// newMCPCommand serves trawl's tools over the Model Context Protocol on stdio.
func newMCPCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "mcp",
		Short: "Run the MCP server on stdio for agent hosts",
		RunE: func(cmd *cobra.Command, args []string) error {
			return mcpserver.Serve(cmd.Context(), Version)
		},
	}
}

type researchFlags struct {
	output       string
	sources      []string
	pdfs         []string
	maxPerSource int
	model        string
	depth        int
	noHandoff    bool
	handoff      bool
	handoffOff   bool
	preset       string
	configPath   string
	taskFile     string
	dryRun       bool
	review       bool
	recencyYears int
	maxSources   int
	audience     string
	maxPages     int
	maxPapers    int
	backend      string
	quiet        bool
	resume       bool
}

func newResearchCommand() *cobra.Command {
	flags := &researchFlags{}
	cmd := &cobra.Command{
		Use:   "research [INSTRUCTION]",
		Short: "Run the full pipeline on INSTRUCTION (or the instruction in --task)",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runResearch(cmd, args, flags)
		},
	}
	cmd.Flags().StringVarP(&flags.output, "output", "o", "", "Output directory (default: runs/<timestamp>).")
	cmd.Flags().StringArrayVarP(&flags.sources, "source", "s", nil,
		"Scout to enable (repeatable; overrides config): arxiv, wikipedia, semantic_scholar, github, web.")
	cmd.Flags().StringArrayVar(&flags.pdfs, "pdf", nil, "Local PDF to ingest (repeatable).")
	cmd.Flags().IntVarP(&flags.maxPerSource, "max-per-source", "n", 0,
		"Max evidence items per source per question.")
	cmd.Flags().StringVarP(&flags.model, "model", "m", "", "Model name for the LLM backend.")
	cmd.Flags().IntVarP(&flags.depth, "depth", "d", 0,
		"Research rounds (1-5); >1 digs into gaps and contradictions.")
	cmd.Flags().BoolVar(&flags.noHandoff, "no-handoff", false,
		"Skip writing handoff.json / handoff.md.")
	cmd.Flags().BoolVar(&flags.handoff, "handoff", false, "Force handoff output on.")
	cmd.Flags().BoolVar(&flags.handoffOff, "handoff-off", false, "Force handoff output off.")
	cmd.Flags().StringVar(&flags.preset, "preset", "",
		"quick | survey | deep - bundles depth, budgets and page limits.")
	cmd.Flags().StringVar(&flags.configPath, "config", "",
		"Explicit TOML config file (overrides trawl.toml).")
	cmd.Flags().StringVar(&flags.taskFile, "task", "",
		"Agent task file (.json/.toml): {instruction, config, plan}.")
	cmd.Flags().BoolVar(&flags.dryRun, "dry-run", false,
		"Show the resolved config and planned questions; no network.")
	cmd.Flags().BoolVar(&flags.review, "review", false,
		"Edit the plan interactively before running.")
	cmd.Flags().IntVar(&flags.recencyYears, "recency-years", 0,
		"Only sources from the last N years.")
	cmd.Flags().IntVar(&flags.maxSources, "max-sources", 0,
		"Hard cap on unique sources (0 = unlimited).")
	cmd.Flags().StringVar(&flags.audience, "audience", "",
		"Reader of the paper (engineer, researcher, executive).")
	cmd.Flags().IntVar(&flags.maxPages, "max-pages", 0,
		"Max pages of the generated paper.")
	cmd.Flags().IntVar(&flags.maxPapers, "max-papers", 0,
		"Max full-text papers to include in the analysis context.")
	cmd.Flags().StringVar(&flags.backend, "backend", "",
		"LLM backend: auto, subq, openai (secrets come from env vars only).")
	cmd.Flags().BoolVarP(&flags.quiet, "quiet", "q", false,
		"Suppress live progress output.")
	cmd.Flags().BoolVar(&flags.resume, "resume", false,
		"Continue an interrupted run in -o/--output from its last checkpoint.")
	cmd.MarkFlagsMutuallyExclusive("resume", "dry-run")
	cmd.MarkFlagsMutuallyExclusive("resume", "review")
	return cmd
}

func runResearch(cmd *cobra.Command, args []string, flags *researchFlags) error {
	instruction := ""
	if len(args) > 0 {
		instruction = args[0]
	}
	if flags.taskFile != "" && instruction == "" {
		instruction = config.TaskInstruction(flags.taskFile)
	}
	if instruction == "" && !flags.resume {
		return fmt.Errorf("INSTRUCTION is required (or provide --task with an instruction)")
	}

	changed := cmd.Flags().Changed
	cliLayer := map[string]any{}
	if len(flags.sources) > 0 {
		cliLayer["sources"] = flags.sources
	}
	if changed("max-per-source") {
		cliLayer["max_per_source"] = flags.maxPerSource
	}
	if changed("model") {
		cliLayer["model"] = flags.model
	}
	if changed("depth") {
		cliLayer["depth"] = flags.depth
	}
	if flags.noHandoff || flags.handoffOff {
		cliLayer["handoff"] = false
	} else if changed("handoff") {
		cliLayer["handoff"] = flags.handoff
	}
	if changed("recency-years") {
		cliLayer["recency_years"] = flags.recencyYears
	}
	if changed("max-sources") {
		cliLayer["max_sources"] = flags.maxSources
	}
	if changed("audience") {
		cliLayer["audience"] = flags.audience
	}
	if changed("max-pages") {
		cliLayer["max_pages"] = flags.maxPages
	}
	if changed("max-papers") {
		cliLayer["max_papers"] = flags.maxPapers
	}
	if changed("backend") {
		cliLayer["backend"] = flags.backend
	}
	if changed("output") {
		cliLayer["output"] = flags.output
	}

	settings, err := config.Load(config.LoadOptions{
		CLI:        cliLayer,
		ConfigPath: flags.configPath,
		Preset:     flags.preset,
		TaskFile:   flags.taskFile,
	})
	if err != nil {
		return err
	}

	presetPlan := []records.SubQuestion{}
	if flags.taskFile != "" {
		presetPlan, err = config.TaskSubQuestions(flags.taskFile)
		if err != nil {
			return err
		}
	}

	if flags.dryRun || flags.review {
		showPlan(instruction, settings, presetPlan)
		if flags.dryRun {
			return nil
		}
		edited, err := reviewPlan(cmd.Context(), instruction, presetPlan, settings)
		if err != nil {
			return err
		}
		if edited == nil {
			return fmt.Errorf("aborted")
		}
		presetPlan = edited
	}

	out := settings.Output
	if out == "" {
		out = trawl.DefaultRunDir()
	}
	if !flags.resume {
		out = trawl.UniqueRunDir(out)
	}
	runConfig := trawl.RunConfig{
		OutputDir:      out,
		Sources:        settings.Sources,
		PDFPaths:       flags.pdfs,
		MaxPerSource:   settings.MaxPerSource,
		Model:          settings.Model,
		Depth:          settings.Depth,
		Handoff:        settings.Handoff,
		MaxSources:     settings.MaxSources,
		RecencyYears:   settings.RecencyYears,
		AllowedDomains: settings.AllowedDomains,
		ExcludeDomains: settings.ExcludeDomains,
		MustInclude:    settings.MustInclude,
		Audience:       settings.Audience,
		MaxPages:       settings.MaxPages,
		MaxPapers:      settings.MaxPapers,
		PresetPlan:     presetPlan,
		Backend:        settings.Backend,
	}
	if !flags.quiet {
		var progressMu sync.Mutex
		runConfig.Progress = func(event trawl.ProgressEvent) {
			progressMu.Lock()
			defer progressMu.Unlock()
			if event.Total > 0 {
				fmt.Fprintf(os.Stderr, "[%-8s %d/%d] %s\n",
					event.Stage, event.Current, event.Total, event.Message)
			} else {
				fmt.Fprintf(os.Stderr, "[%-8s] %s\n", event.Stage, event.Message)
			}
		}
	}
	client, err := llm.GetClient(settings.Model, settings.Backend)
	if err != nil {
		return err
	}
	fmt.Printf("output        : %s\n", out)
	var result trawl.RunResult
	if flags.resume {
		result, err = trawl.Resume(cmd.Context(), runConfig, client)
	} else {
		result, err = trawl.Run(cmd.Context(), instruction, runConfig, client)
	}
	if err != nil {
		if !flags.resume {
			fmt.Fprintf(os.Stderr,
				"The run stopped early. Nothing is lost: continue it with:\n  trawl research --resume -o %s\n", out)
		}
		return err
	}
	fmt.Printf("rounds        : %d\n", result.Rounds)
	if len(result.FollowUps) > 0 {
		fmt.Printf("follow-ups    : %d questions\n", len(result.FollowUps))
	}
	fmt.Printf("evidence      : %d items from %d sources\n",
		result.Scout.Store.Len(), result.Scout.Store.SourceCount())
	if len(result.Scout.Errors) > 0 {
		fmt.Printf("scout errors  : %d (see report.md)\n", len(result.Scout.Errors))
	}
	fmt.Printf("decisions     : %d\n", len(result.Decisions))
	if len(result.Problems) > 0 {
		fmt.Printf("verification  : %d problem(s) (see report.md)\n", len(result.Problems))
	}
	if result.HandoffPath != "" {
		fmt.Printf("handoff       : %s\n", result.HandoffPath)
	}
	fmt.Println("wrote         : paper.md, brief.md, design_brief.md, analysis.*, papers.*, evidence.*, report.md")
	return nil
}

func showPlan(instruction string, settings config.Settings, presetPlan []records.SubQuestion) {
	fmt.Printf("instruction    : %s\n", instruction)
	fmt.Println(config.Describe(settings))
	client, err := llm.GetClient(settings.Model, settings.Backend)
	if err != nil {
		fmt.Printf("backend        : unavailable - %v\n", err)
	} else {
		fmt.Printf("backend        : %s (%s)\n", client.Model(), clientType(client))
	}
	if len(presetPlan) > 0 {
		fmt.Println("plan           : (from task file)")
		for _, question := range presetPlan {
			fmt.Printf("  %s: %s\n", question.ID, question.Question)
		}
	} else {
		fmt.Println("plan           : generated by the planner at run time")
	}
}

func clientType(client llm.Client) string {
	kind := reflect.TypeOf(client)
	if kind.Kind() == reflect.Ptr {
		return kind.Elem().Name()
	}
	return kind.Name()
}

// reviewPlan lets the user edit the plan before the run. A nil result aborts.
func reviewPlan(
	ctx context.Context,
	instruction string,
	presetPlan []records.SubQuestion,
	settings config.Settings,
) ([]records.SubQuestion, error) {
	if len(presetPlan) == 0 {
		client, err := llm.GetClient(settings.Model, settings.Backend)
		if err != nil {
			return nil, err
		}
		plan, err := trawl.MakePlan(ctx, instruction, client)
		if err != nil {
			return nil, err
		}
		presetPlan = plan.SubQuestions
	}
	numbered := make([]string, 0, len(presetPlan))
	for index, question := range presetPlan {
		numbered = append(numbered, fmt.Sprintf("%d. %s", index+1, question.Question))
	}
	edited, unchanged, err := editText(strings.Join(numbered, "\n"))
	if err != nil {
		return nil, err
	}
	if unchanged {
		fmt.Println("plan unchanged")
		return presetPlan, nil
	}
	seen := map[string]bool{}
	out := []records.SubQuestion{}
	for _, line := range strings.Split(edited, "\n") {
		text := strings.TrimSpace(line)
		if dot := strings.Index(text, ". "); dot > 0 && isNumber(text[:dot]) {
			text = text[dot+2:]
		}
		if text == "" || seen[strings.ToLower(text)] {
			continue
		}
		seen[strings.ToLower(text)] = true
		out = append(out, records.SubQuestion{ID: fmt.Sprintf("Q%d", len(out)+1), Question: text})
	}
	if len(out) == 0 {
		fmt.Println("empty plan - aborting")
		return nil, nil
	}
	return out, nil
}

func isNumber(text string) bool {
	if text == "" {
		return false
	}
	for _, r := range text {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// editText opens the user's editor on a temp file. It reports whether the text
// was left unchanged.
func editText(text string) (string, bool, error) {
	file, err := os.CreateTemp("", "trawl-plan-*.txt")
	if err != nil {
		return "", false, err
	}
	path := file.Name()
	defer os.Remove(path)
	if _, err := file.WriteString(text); err != nil {
		file.Close()
		return "", false, err
	}
	if err := file.Close(); err != nil {
		return "", false, err
	}
	editor := os.Getenv("VISUAL")
	if editor == "" {
		editor = os.Getenv("EDITOR")
	}
	if editor == "" {
		if filepath.Separator == '\\' {
			editor = "notepad"
		} else {
			editor = "vi"
		}
	}
	parts := strings.Fields(editor)
	command := exec.Command(parts[0], append(parts[1:], path)...)
	command.Stdin, command.Stdout, command.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := command.Run(); err != nil {
		return "", false, err
	}
	updated, err := os.ReadFile(path)
	if err != nil {
		return "", false, err
	}
	return string(updated), string(updated) == text, nil
}

func newHandoffCommand() *cobra.Command {
	group := &cobra.Command{
		Use:   "handoff",
		Short: "Review and act on proposed decisions (autopilot handoff)",
	}
	var listPath string
	list := &cobra.Command{
		Use:   "list [PATH]",
		Short: "Show every decision and its status",
		RunE: func(cmd *cobra.Command, args []string) error {
			path := listPath
			if len(args) > 0 {
				path = args[0]
			}
			instruction, items, err := trawl.LoadHandoff(path)
			if err != nil {
				return err
			}
			fmt.Printf("instruction: %s\n", instruction)
			if len(items) == 0 {
				fmt.Println("no decisions")
			}
			for _, item := range items {
				fmt.Printf("%-4s [%-11s] %s: %s\n", item.ID, item.Status, item.Topic, item.Action)
			}
			return nil
		},
	}
	list.Flags().StringVar(&listPath, "path", "handoff.json", "Handoff file")

	var (
		approveNote, approvePath string
		rejectNote, rejectPath   string
		doneNote, donePath       string
		showPath                 string
	)
	approve := &cobra.Command{
		Use:   "approve ITEM_ID",
		Short: "Mark a decision as approved for implementation",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return setStatus(approvePath, args[0], "approved", approveNote)
		},
	}
	approve.Flags().StringVar(&approveNote, "note", "", "Why it was approved.")
	approve.Flags().StringVar(&approvePath, "path", "handoff.json", "Handoff file")
	reject := &cobra.Command{
		Use:   "reject ITEM_ID",
		Short: "Mark a decision as rejected",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return setStatus(rejectPath, args[0], "rejected", rejectNote)
		},
	}
	reject.Flags().StringVar(&rejectNote, "note", "", "Why it was rejected.")
	reject.Flags().StringVar(&rejectPath, "path", "handoff.json", "Handoff file")
	done := &cobra.Command{
		Use:   "done ITEM_ID",
		Short: "Mark a decision as implemented",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return setStatus(donePath, args[0], "implemented", doneNote)
		},
	}
	done.Flags().StringVar(&doneNote, "note", "", "What was implemented, PR link, etc.")
	done.Flags().StringVar(&donePath, "path", "handoff.json", "Handoff file")
	show := &cobra.Command{
		Use:   "show ITEM_ID",
		Short: "Show one decision with its rationale and sources",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			instruction, items, err := trawl.LoadHandoff(showPath)
			if err != nil {
				return err
			}
			for _, item := range items {
				if item.ID == args[0] {
					fmt.Println(trawl.HandoffToMarkdown(instruction, []records.HandoffItem{item}))
					return nil
				}
			}
			return fmt.Errorf("no handoff item %q", args[0])
		},
	}
	show.Flags().StringVar(&showPath, "path", "handoff.json", "Handoff file")
	group.AddCommand(list, approve, reject, done, show)
	return group
}

func setStatus(path, itemID, status, note string) error {
	item, err := trawl.SetStatus(path, itemID, status, note)
	if err != nil {
		return err
	}
	fmt.Printf("%s: now %s\n", item.ID, item.Status)
	return nil
}

func newScoutsCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "scouts",
		Short: "List available scouts and the keys they optionally use",
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Println("arxiv            - no key")
			fmt.Println("wikipedia        - no key")
			fmt.Println("semantic_scholar - no key (rate limited; S2_API_KEY recommended)")
			fmt.Println("github           - no key (rate limited; GITHUB_TOKEN recommended)")
			fmt.Println("web              - no key (DuckDuckGo HTML); TAVILY_API_KEY improves results, agent-browser optional")
			fmt.Println("pdf              - local/open-access PDF full text; pure-Go extraction")
		},
	}
}

func newInitCommand() *cobra.Command {
	var force bool
	cmd := &cobra.Command{
		Use:   "init [PATH]",
		Short: "Scaffold a trawl.toml project config",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			path := "."
			if len(args) > 0 {
				path = args[0]
			}
			written, err := config.WriteExample(path, force)
			if err != nil {
				return err
			}
			fmt.Printf("wrote %s\n", written)
			return nil
		},
	}
	cmd.Flags().BoolVar(&force, "force", false, "Overwrite an existing trawl.toml.")
	return cmd
}

func newDoctorCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "doctor",
		Short: "Show the resolved model backend, config and optional dependencies",
		Run: func(cmd *cobra.Command, args []string) {
			runDoctor(cmd.OutOrStdout())
		},
	}
}

func runDoctor(out io.Writer) {
	settings, err := config.Load(config.LoadOptions{})
	if err != nil {
		fmt.Fprintf(out, "config error: %v\n", err)
	} else {
		fmt.Fprintln(out, config.Describe(settings))
	}
	model, backend := "", "auto"
	if err == nil {
		model, backend = settings.Model, settings.Backend
	}
	client, clientErr := llm.GetClient(model, backend)
	if clientErr != nil {
		fmt.Fprintf(out, "model backend: unavailable - %v\n", clientErr)
	} else {
		fmt.Fprintf(out, "model backend: %s (%s)\n", client.Model(), clientType(client))
	}
	fmt.Fprintln(out, "pdf: available (github.com/ledongthuc/pdf)")
}
