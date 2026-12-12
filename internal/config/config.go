// Package config provides layered configuration for research runs.
//
// Precedence (highest wins): CLI flags > environment > --config file >
// project trawl.toml > user config > presets > built-in defaults. Secrets are
// never stored in config files; model credentials come from environment
// variables only.
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/BurntSushi/toml"

	"github.com/Noriegoh/trawl/internal/records"
)

// AllSources are the built-in scouts.
var AllSources = []string{"arxiv", "wikipedia", "semantic_scholar", "github", "web"}

const (
	UserConfigName    = "config.toml"
	ProjectConfigName = "trawl.toml"
)

// Settings is the merged configuration for one run.
type Settings struct {
	Sources        []string `json:"sources"`
	Depth          int      `json:"depth"`
	MaxPerSource   int      `json:"max_per_source"`
	Output         string   `json:"output"`
	Model          string   `json:"model"`
	Handoff        bool     `json:"handoff"`
	MaxSources     int      `json:"max_sources"`
	RecencyYears   int      `json:"recency_years"`
	AllowedDomains []string `json:"allowed_domains"`
	ExcludeDomains []string `json:"exclude_domains"`
	MustInclude    []string `json:"must_include"`
	Audience       string   `json:"audience"`
	MaxPages       int      `json:"max_pages"`
	MaxPapers      int      `json:"max_papers"`
	Backend        string   `json:"backend"`
}

// Default returns the built-in settings.
func Default() Settings {
	return Settings{
		Sources:        append([]string{}, AllSources...),
		Depth:          1,
		MaxPerSource:   3,
		Handoff:        true,
		Audience:       "engineer",
		MaxPages:       6,
		MaxPapers:      8,
		Backend:        "auto",
		AllowedDomains: []string{},
		ExcludeDomains: []string{},
		MustInclude:    []string{},
	}
}

// Presets bundle depth, budgets, and page limits.
var Presets = map[string]map[string]any{
	"quick":  {"depth": 1, "max_per_source": 2, "max_sources": 40, "max_pages": 3, "max_papers": 3},
	"survey": {"depth": 2, "max_per_source": 4, "max_sources": 150, "max_pages": 8, "max_papers": 8},
	"deep":   {"depth": 4, "max_per_source": 6, "max_sources": 400, "max_pages": 15, "max_papers": 12},
}

var envMap = map[string]string{
	"TRAWL_SOURCES":         "sources",
	"TRAWL_DEPTH":           "depth",
	"TRAWL_MAX_PER_SOURCE":  "max_per_source",
	"TRAWL_OUTPUT":          "output",
	"TRAWL_MODEL":           "model",
	"TRAWL_HANDOFF":         "handoff",
	"TRAWL_MAX_SOURCES":     "max_sources",
	"TRAWL_RECENCY_YEARS":   "recency_years",
	"TRAWL_ALLOWED_DOMAINS": "allowed_domains",
	"TRAWL_EXCLUDE_DOMAINS": "exclude_domains",
	"TRAWL_MUST_INCLUDE":    "must_include",
	"TRAWL_AUDIENCE":        "audience",
	"TRAWL_MAX_PAGES":       "max_pages",
	"TRAWL_MAX_PAPERS":      "max_papers",
	"TRAWL_BACKEND":         "backend",
}

// LoadOptions are the per-invocation inputs to layered loading.
type LoadOptions struct {
	CLI        map[string]any
	ConfigPath string
	Preset     string
	TaskFile   string
	Cwd        string
}

// Load merges every layer into one validated Settings value.
func Load(opts LoadOptions) (Settings, error) {
	cwd := opts.Cwd
	if cwd == "" {
		var err error
		cwd, err = os.Getwd()
		if err != nil {
			return Settings{}, err
		}
	}
	var layers []map[string]any

	if opts.Preset != "" {
		preset, ok := Presets[opts.Preset]
		if !ok {
			return Settings{}, fmt.Errorf("unknown preset %q", opts.Preset)
		}
		layers = append(layers, preset)
	}
	if userConfig := UserConfigPath(); userConfig != "" && fileExists(userConfig) {
		layer, err := readTOML(userConfig)
		if err != nil {
			return Settings{}, err
		}
		layers = append(layers, layer)
	}
	if project := FindProjectConfig(cwd); project != "" {
		layer, err := readTOML(project)
		if err != nil {
			return Settings{}, err
		}
		layers = append(layers, layer)
	}
	if opts.ConfigPath != "" {
		layer, err := readTOML(opts.ConfigPath)
		if err != nil {
			return Settings{}, err
		}
		layers = append(layers, layer)
	}
	task, err := ReadTask(opts.TaskFile)
	if err != nil {
		return Settings{}, err
	}
	if taskConfig, ok := task["config"].(map[string]any); ok {
		layers = append(layers, taskConfig)
	}
	layers = append(layers, envLayer())
	if opts.CLI != nil {
		present := map[string]any{}
		for key, value := range opts.CLI {
			if value != nil {
				present[key] = value
			}
		}
		layers = append(layers, present)
	}

	merged := map[string]any{}
	for _, layer := range layers {
		for key, value := range layer {
			merged[key] = value
		}
	}
	known := fieldNames()
	filtered := map[string]any{}
	for key, value := range merged {
		if known[key] {
			filtered[key] = value
		}
	}

	settings := Default()
	encoded, err := json.Marshal(filtered)
	if err != nil {
		return Settings{}, err
	}
	if err := json.Unmarshal(encoded, &settings); err != nil {
		return Settings{}, fmt.Errorf("invalid configuration value: %w", err)
	}
	if err := Validate(&settings); err != nil {
		return Settings{}, err
	}
	return settings, nil
}

// Validate rejects out-of-range or unknown settings.
func Validate(s *Settings) error {
	for _, source := range s.Sources {
		if source != "pdf" && !contains(AllSources, source) {
			return fmt.Errorf("unknown source(s) [%s]; choose from %v or 'pdf'", source, AllSources)
		}
	}
	if s.Depth < 1 || s.Depth > 5 {
		return fmt.Errorf("depth must be between 1 and 5")
	}
	if s.MaxPerSource < 1 {
		return fmt.Errorf("max_per_source must be >= 1")
	}
	switch s.Backend {
	case "auto", "subq", "openai":
	default:
		return fmt.Errorf("backend must be one of auto, subq, openai")
	}
	if s.MaxSources < 0 || s.RecencyYears < 0 || s.MaxPages < 1 || s.MaxPapers < 1 {
		return fmt.Errorf("max_sources/recency_years must be >= 0 and max_pages/max_papers >= 1")
	}
	return nil
}

// Describe renders the resolved settings for --dry-run.
func Describe(s Settings) string {
	sources := strings.Join(s.Sources, ", ")
	if sources == "" {
		sources = "(none)"
	}
	maxSources := "unlimited"
	if s.MaxSources > 0 {
		maxSources = strconv.Itoa(s.MaxSources)
	}
	recency := "any"
	if s.RecencyYears > 0 {
		recency = fmt.Sprintf("last %dy", s.RecencyYears)
	}
	model := s.Model
	if model == "" {
		model = "(default)"
	}
	lines := []string{
		"sources        : " + sources,
		fmt.Sprintf("depth          : %d", s.Depth),
		fmt.Sprintf("per source     : %d", s.MaxPerSource),
		"max sources    : " + maxSources,
		"recency        : " + recency,
		"allowed domains: " + orDefault(strings.Join(s.AllowedDomains, ", "), "unrestricted"),
		"exclude domains: " + orDefault(strings.Join(s.ExcludeDomains, ", "), "none"),
		"must include   : " + orDefault(strings.Join(s.MustInclude, ", "), "none"),
		"audience       : " + s.Audience,
		fmt.Sprintf("max pages      : %d", s.MaxPages),
		fmt.Sprintf("max papers     : %d", s.MaxPapers),
		fmt.Sprintf("handoff        : %t", s.Handoff),
		fmt.Sprintf("model          : %s (%s)", model, s.Backend),
	}
	return strings.Join(lines, "\n")
}

// ExampleConfig is the scaffold written by `trawl init`.
func ExampleConfig() string {
	return `# trawl.toml - project research configuration
[research]
sources = ["arxiv", "wikipedia", "semantic_scholar", "github", "pdf"]
depth = 1
max_per_source = 3

[constraints]
max_sources = 100
recency_years = 0
allowed_domains = []
exclude_domains = []
must_include = []

[output]
dir = "runs"
handoff = true
audience = "engineer"
max_pages = 6
max_papers = 8

[model]
backend = "auto"
model = "subq-savant-latest"
# credentials come from env vars: TRAWL_LLM_BASE_URL / TRAWL_LLM_API_KEY
`
}

// WriteExample scaffolds a config file and returns its path.
func WriteExample(path string, force bool) (string, error) {
	target := path
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		target = filepath.Join(path, ProjectConfigName)
	} else if err != nil {
		// Treat a missing path as a file name unless it looks like a directory.
		if strings.HasSuffix(path, string(os.PathSeparator)) {
			target = filepath.Join(path, ProjectConfigName)
		}
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return "", err
	}
	if fileExists(target) && !force {
		return "", fmt.Errorf("%s already exists (use --force to overwrite)", target)
	}
	if err := os.WriteFile(target, []byte(ExampleConfig()), 0o644); err != nil {
		return "", err
	}
	return target, nil
}

// ReadTask loads a JSON or TOML task file; a missing path yields an empty map.
func ReadTask(path string) (map[string]any, error) {
	if path == "" {
		return map[string]any{}, nil
	}
	var data map[string]any
	switch strings.ToLower(filepath.Ext(path)) {
	case ".json":
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, &data); err != nil {
			return nil, err
		}
	case ".toml":
		if _, err := toml.DecodeFile(path, &data); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("task file must be .json or .toml")
	}
	if data == nil {
		return nil, fmt.Errorf("task file must contain an object")
	}
	return data, nil
}

// TaskInstruction is the instruction embedded in a task file ("" when absent).
func TaskInstruction(path string) string {
	task, err := ReadTask(path)
	if err != nil {
		return ""
	}
	instruction, _ := task["instruction"].(string)
	return instruction
}

// TaskSubQuestions returns pre-approved sub-questions from a task file, with
// stable IDs and rationale. Both the CLI and the MCP server use this so a task
// file behaves the same everywhere.
func TaskSubQuestions(path string) ([]records.SubQuestion, error) {
	entries, err := TaskPlan(path)
	if err != nil {
		return nil, err
	}
	out := make([]records.SubQuestion, 0, len(entries))
	for index, entry := range entries {
		question, _ := entry["question"].(string)
		if question == "" {
			continue
		}
		id, _ := entry["id"].(string)
		if id == "" {
			id = fmt.Sprintf("Q%d", index+1)
		}
		rationale, _ := entry["rationale"].(string)
		out = append(out, records.SubQuestion{ID: id, Question: question, Rationale: rationale})
	}
	return out, nil
}

// TaskPlan returns pre-approved sub-questions from a task file.
func TaskPlan(path string) ([]map[string]any, error) {
	task, err := ReadTask(path)
	if err != nil {
		return nil, err
	}
	raw, _ := task["plan"].([]any)
	plan := make([]map[string]any, 0, len(raw))
	for _, entry := range raw {
		if item, ok := entry.(map[string]any); ok {
			plan = append(plan, item)
		}
	}
	return plan, nil
}

// UserConfigPath resolves the per-user config file, if any.
func UserConfigPath() string {
	if override := os.Getenv("TRAWL_USER_CONFIG"); override != "" {
		return override
	}
	if base := os.Getenv("APPDATA"); base != "" {
		return filepath.Join(base, "trawl", UserConfigName)
	}
	return ""
}

// FindProjectConfig walks up from start to the git root looking for trawl.toml.
func FindProjectConfig(start string) string {
	current := abs(start)
	for {
		candidate := filepath.Join(current, ProjectConfigName)
		if fileExists(candidate) {
			return candidate
		}
		if dirExists(filepath.Join(current, ".git")) {
			return ""
		}
		parent := filepath.Dir(current)
		if parent == current {
			return ""
		}
		current = parent
	}
}

// FindProjectRoot walks up from start to the nearest git root.
func FindProjectRoot(start string) string {
	current := abs(start)
	for {
		if dirExists(filepath.Join(current, ".git")) {
			return current
		}
		parent := filepath.Dir(current)
		if parent == current {
			return current
		}
		current = parent
	}
}

func readTOML(path string) (map[string]any, error) {
	var data map[string]any
	if _, err := toml.DecodeFile(path, &data); err != nil {
		return nil, err
	}
	return flatten(data), nil
}

// flatten accepts both flat keys and [section] tables (e.g. [research] depth = 1).
func flatten(data map[string]any) map[string]any {
	out := map[string]any{}
	for key, value := range data {
		switch typed := value.(type) {
		case map[string]any:
			for nestedKey, nestedValue := range flatten(typed) {
				out[nestedKey] = nestedValue
			}
		default:
			if key == "dir" {
				out["output"] = value
			} else {
				out[key] = value
			}
		}
	}
	return out
}

func envLayer() map[string]any {
	out := map[string]any{}
	for envName, key := range envMap {
		raw := os.Getenv(envName)
		if raw == "" {
			continue
		}
		out[key] = coerce(key, raw)
	}
	return out
}

func coerce(key, raw string) any {
	switch {
	case key == "sources" || strings.HasSuffix(key, "_domains") || key == "must_include":
		parts := []string{}
		for _, part := range strings.Split(raw, ",") {
			if trimmed := strings.TrimSpace(part); trimmed != "" {
				parts = append(parts, trimmed)
			}
		}
		return parts
	case key == "handoff":
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "1", "true", "yes", "on":
			return true
		}
		return false
	case key == "depth" || key == "max_per_source" || key == "max_sources" ||
		key == "recency_years" || key == "max_pages" || key == "max_papers":
		if value, err := strconv.Atoi(strings.TrimSpace(raw)); err == nil {
			return value
		}
		return raw
	default:
		return raw
	}
}

func fieldNames() map[string]bool {
	return map[string]bool{
		"sources": true, "depth": true, "max_per_source": true, "output": true,
		"model": true, "handoff": true, "max_sources": true, "recency_years": true,
		"allowed_domains": true, "exclude_domains": true, "must_include": true,
		"audience": true, "max_pages": true, "max_papers": true, "backend": true,
	}
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func dirExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

func abs(path string) string {
	if resolved, err := filepath.Abs(path); err == nil {
		return resolved
	}
	return path
}

func contains(values []string, wanted string) bool {
	for _, value := range values {
		if value == wanted {
			return true
		}
	}
	return false
}

func orDefault(value, fallback string) string {
	if value == "" {
		return fallback
	}
	return value
}
