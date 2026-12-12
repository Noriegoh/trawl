// The design brief is the actionable, decision-first view of a research run.
// It is rendered deterministically from the analysis so an implementing agent
// does not have to excavate the proposal from a long analysis document.
package trawl

import (
	"fmt"
	"strings"
)

// DesignBrief renders the research proposal as compact Markdown.
func DesignBrief(analysis map[string]any) string {
	proposal := mapObject(analysis, "research_proposal")
	lines := []string{"# Design brief", ""}
	if proposal == nil {
		lines = append(lines, "_No research proposal was produced for this run._")
		return strings.Join(lines, "\n")
	}
	confidence := mapString(proposal, "confidence")
	if confidence == "" {
		confidence = "unknown"
	}
	lines = append(lines,
		"**Confidence:** "+confidence,
		"",
		"## Thesis",
		mapString(proposal, "thesis"),
	)

	components := mapList(proposal, "components")
	if len(components) > 0 {
		lines = append(lines, "", "## Components")
		for index, raw := range components {
			component := asObject(raw)
			if component == nil {
				continue
			}
			lines = append(lines, "", fmt.Sprintf("### %d. %s", index+1, mapString(component, "name")))
			if mechanism := mapString(component, "mechanism"); mechanism != "" {
				lines = append(lines, mechanism)
			}
			if provenance := provenanceLine(component); provenance != "" {
				lines = append(lines, "", provenance)
			}
			if adaptation := mapString(component, "adaptation"); adaptation != "" {
				lines = append(lines, "- Adaptation: "+adaptation)
			}
			if compatibility := mapString(component, "compatibility"); compatibility != "" {
				lines = append(lines, "- Compatibility: "+compatibility)
			}
			for _, risk := range stringsOf(mapList(component, "risks")) {
				lines = append(lines, "- Risk: "+risk)
			}
		}
	}

	if steps := stringsOf(mapList(proposal, "algorithm_steps")); len(steps) > 0 {
		lines = append(lines, "", "## Algorithm")
		for index, step := range steps {
			lines = append(lines, fmt.Sprintf("%d. %s", index+1, step))
		}
	}

	if choices := mapList(proposal, "design_choices"); len(choices) > 0 {
		lines = append(lines, "", "## Design choices")
		for _, raw := range choices {
			choice := asObject(raw)
			if choice == nil {
				continue
			}
			lines = append(lines, fmt.Sprintf(
				"- **%s** (%s): %s",
				mapString(choice, "choice"),
				mapString(choice, "basis"),
				mapString(choice, "rationale"),
			))
			if alternatives := stringsOf(mapList(choice, "alternatives")); len(alternatives) > 0 {
				lines = append(lines, "  - Alternatives: "+strings.Join(alternatives, "; "))
			}
			if cites := citations(stringsOf(mapList(choice, "evidence_ids"))); cites != "" {
				lines = append(lines, "  - Evidence: "+cites)
			}
		}
	}

	if hypotheses := stringsOf(mapList(proposal, "testable_hypotheses")); len(hypotheses) > 0 {
		lines = append(lines, "", "## Testable hypotheses")
		for _, hypothesis := range hypotheses {
			lines = append(lines, "- "+hypothesis)
		}
	}

	plan := mapObject(proposal, "experiment_plan")
	if plan != nil {
		lines = append(lines, "", "## Experiment plan")
		for _, key := range []string{
			"baselines", "ablations", "metrics", "datasets_or_inputs",
			"acceptance_criteria", "compute_and_data_needs",
		} {
			if values := stringsOf(mapList(plan, key)); len(values) > 0 {
				lines = append(lines, fmt.Sprintf("- **%s:** %s", strings.ReplaceAll(key, "_", " "), strings.Join(values, "; ")))
			}
		}
		if milestones := mapList(plan, "milestones"); len(milestones) > 0 {
			lines = append(lines, "", "### Milestones")
			for _, raw := range milestones {
				milestone := asObject(raw)
				if milestone == nil {
					continue
				}
				lines = append(lines, fmt.Sprintf(
					"- **%s** - %s (exit: %s)",
					mapString(milestone, "phase"),
					mapString(milestone, "goal"),
					mapString(milestone, "exit_criteria"),
				))
			}
		}
	}

	critique := mapObject(proposal, "proposal_critique")
	if critique != nil {
		lines = append(lines, "", "## Proposal critique")
		for _, key := range []string{"weaknesses", "missing_evidence", "what_would_change_the_design"} {
			for _, value := range stringsOf(mapList(critique, key)) {
				lines = append(lines, fmt.Sprintf("- **%s:** %s", strings.ReplaceAll(key, "_", " "), value))
			}
		}
	}

	labels := map[string]string{
		"integration_risks":       "Integration risks",
		"unsupported_assumptions": "Unsupported assumptions",
	}
	for _, key := range []string{"integration_risks", "unsupported_assumptions"} {
		if values := stringsOf(mapList(proposal, key)); len(values) > 0 {
			lines = append(lines, "", "## "+labels[key])
			for _, value := range values {
				lines = append(lines, "- "+value)
			}
		}
	}
	return strings.Join(lines, "\n")
}

func provenanceLine(component map[string]any) string {
	papers := stringsOf(mapList(component, "source_papers"))
	evidences := stringsOf(mapList(component, "evidence_ids"))
	if len(papers) == 0 && len(evidences) == 0 {
		return ""
	}
	parts := []string{}
	if len(papers) > 0 {
		parts = append(parts, "from "+strings.Join(papers, ", "))
	}
	if cites := citations(evidences); cites != "" {
		parts = append(parts, "evidence "+cites)
	}
	return "- Provenance: " + strings.Join(parts, "; ")
}

func citations(ids []string) string {
	quoted := make([]string, 0, len(ids))
	for _, id := range ids {
		quoted = append(quoted, "["+id+"]")
	}
	return strings.Join(quoted, " ")
}

func asObject(value any) map[string]any {
	object, _ := value.(map[string]any)
	return object
}

func mapString(m map[string]any, key string) string {
	if m == nil {
		return ""
	}
	text, _ := m[key].(string)
	return text
}

func mapList(m map[string]any, key string) []any {
	if m == nil {
		return nil
	}
	list, _ := m[key].([]any)
	return list
}

func mapObject(m map[string]any, key string) map[string]any {
	if m == nil {
		return nil
	}
	return asObject(m[key])
}

func stringsOf(list []any) []string {
	out := make([]string, 0, len(list))
	for _, item := range list {
		if text, ok := item.(string); ok {
			out = append(out, text)
		}
	}
	return out
}
