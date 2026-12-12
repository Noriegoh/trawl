// Autopilot handoff: turn proposed decisions into an actionable queue.
//
// trawl never executes decisions itself. It packages them so that either a
// human or an AI coding agent can act, and records approve/reject/implement
// state back into handoff.json.
package trawl

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/records"
)

// HandoffStatuses are the allowed item states.
var HandoffStatuses = []string{"proposed", "approved", "rejected", "implemented"}

type handoffFile struct {
	Instruction string                `json:"instruction"`
	Mode        string                `json:"mode"`
	Items       []records.HandoffItem `json:"items"`
}

// BuildHandoff packages decisions, keeping only evidence that exists in the
// store.
func BuildHandoff(
	instruction string,
	decisions []records.Decision,
	store *evidence.Store,
) []records.HandoffItem {
	items := []records.HandoffItem{}
	for _, decision := range decisions {
		evidences := []string{}
		for _, id := range decision.EvidenceIDs {
			if store.Get(id) != nil {
				evidences = append(evidences, id)
			}
		}
		sources := []string{}
		seen := map[string]bool{}
		for _, id := range evidences {
			item := store.Get(id)
			if item == nil || seen[item.Source.URL] {
				continue
			}
			seen[item.Source.URL] = true
			sources = append(sources, item.Source.URL)
		}
		itemID := decision.ID
		if itemID == "" {
			itemID = fmt.Sprintf("D%d", len(items)+1)
		}
		alternatives := decision.Alternatives
		if alternatives == nil {
			alternatives = []string{}
		}
		items = append(items, records.HandoffItem{
			ID:           itemID,
			Topic:        decision.Topic,
			Action:       decision.Decision,
			Alternatives: alternatives,
			Rationale:    decision.Rationale,
			Evidence:     evidences,
			Sources:      sources,
			Status:       "proposed",
		})
	}
	return items
}

// HandoffToJSON renders the machine-readable handoff.
func HandoffToJSON(instruction string, items []records.HandoffItem) (string, error) {
	// trawl proposes; a human or agent executes.
	data, err := json.MarshalIndent(handoffFile{
		Instruction: instruction,
		Mode:        "propose",
		Items:       items,
	}, "", "  ")
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// HandoffToMarkdown renders the human-readable handoff.
func HandoffToMarkdown(instruction string, items []records.HandoffItem) string {
	lines := []string{
		"# Autopilot handoff",
		"",
		"**Instruction:** " + instruction,
		"",
		"trawl proposes these decisions. A human or an AI agent approves and " +
			"executes them, then records the outcome.",
		"",
	}
	if len(items) == 0 {
		lines = append(lines, "_No decisions were proposed from the evidence._")
		return strings.Join(lines, "\n")
	}
	for _, item := range items {
		cites := "_no citations_"
		if len(item.Evidence) > 0 {
			quoted := make([]string, 0, len(item.Evidence))
			for _, id := range item.Evidence {
				quoted = append(quoted, "["+id+"]")
			}
			cites = strings.Join(quoted, " ")
		}
		rationale := item.Rationale
		if rationale == "" {
			rationale = "n/a"
		}
		lines = append(lines,
			fmt.Sprintf("## %s - %s (%s)", item.ID, item.Topic, item.Status),
			"",
			"**Action:** "+item.Action,
			"",
			"**Rationale:** "+rationale,
			"",
			"**Evidence:** "+cites,
		)
		if len(item.Sources) > 0 {
			lines = append(lines, "")
			for _, source := range item.Sources {
				lines = append(lines, "- "+source)
			}
		}
		if len(item.Alternatives) > 0 {
			lines = append(lines, "", "**Alternatives:** "+strings.Join(item.Alternatives, ", "))
		}
		if item.Note != "" {
			lines = append(lines, "", "**Note:** "+item.Note)
		}
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
}

// LoadHandoff reads a handoff JSON file.
func LoadHandoff(path string) (string, []records.HandoffItem, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", nil, err
	}
	var file handoffFile
	if err := json.Unmarshal(data, &file); err != nil {
		return "", nil, err
	}
	return file.Instruction, file.Items, nil
}

// SaveHandoff writes handoff JSON and its Markdown sibling.
func SaveHandoff(path, instruction string, items []records.HandoffItem) error {
	asJSON, err := HandoffToJSON(instruction, items)
	if err != nil {
		return err
	}
	if err := os.WriteFile(path, []byte(asJSON), 0o644); err != nil {
		return err
	}
	markdownPath := strings.TrimSuffix(path, filepath.Ext(path)) + ".md"
	return os.WriteFile(markdownPath, []byte(HandoffToMarkdown(instruction, items)), 0o644)
}

// SetStatus updates one handoff item and persists the result.
func SetStatus(path, itemID, status, note string) (records.HandoffItem, error) {
	allowed := false
	for _, candidate := range HandoffStatuses {
		if candidate == status {
			allowed = true
			break
		}
	}
	if !allowed {
		return records.HandoffItem{}, fmt.Errorf("status must be one of %v", HandoffStatuses)
	}
	instruction, items, err := LoadHandoff(path)
	if err != nil {
		return records.HandoffItem{}, err
	}
	for index := range items {
		if items[index].ID != itemID {
			continue
		}
		items[index].Status = status
		if note != "" {
			items[index].Note = note
		}
		if err := SaveHandoff(path, instruction, items); err != nil {
			return records.HandoffItem{}, err
		}
		return items[index], nil
	}
	return records.HandoffItem{}, fmt.Errorf("no handoff item %q", itemID)
}
