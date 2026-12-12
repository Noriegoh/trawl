// The writer stage produces the paper and the implementation brief from the
// verified analysis plus the evidence store, citing evidence IDs throughout.
package trawl

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/records"
)

// PaperSystem prompts the final research report.
const PaperSystem = `You are the writing stage of a rigorous research agent.
Write a technical comparative research report from the analysis provided.
The goal is deep cross-paper analysis that helps an engineer or researcher
make decisions, not a paper-by-paper abstract summary. Rules:
- Every substantive claim MUST cite an evidence ID like [E12ab34cd56].
- Never invent citations, numbers, or claims not in the analysis.
- Use the structured research proposal in the analysis as the source of the
  proposed algorithm/system; do not invent a different design while writing.
- Keep reported paper results separate from the proposed cross-paper synthesis.
- Distinguish each paper's reported results from cross-paper interpretation.
- Explain methods, assumptions, experimental setups, and where comparisons
  are not valid because the setups differ.
- Surface disagreements and gaps explicitly; do not force a consensus.
- Clearly mark open questions as "Open question".
Sections: Title, Executive summary, Research question, Paper-by-paper
technical analysis, Comparative method analysis, Proposed integrated
algorithm/system (including component provenance and integration risks),
Experiment plan (baselines, ablations, metrics, milestones, acceptance
criteria), Proposal critique, Results and comparability, Agreements and
disagreements, Implementation implications, Limitations and evidence gaps,
Open questions, References.`

// BriefSystem prompts the implementation brief.
const BriefSystem = `You are writing an implementation brief for an engineer
(or an AI coding agent) who must act on the research. Rules:
- Every recommendation must cite evidence IDs like [E12ab34cd56].
- Be concrete: data structures, complexity, parameters, pitfalls.
- Base the algorithm summary and implementation steps on the structured
  research proposal in the analysis. Distinguish evidence-backed choices from
  hypotheses and do not invent source support.
Sections: Goal, Proposed system, Algorithm summary, Component provenance,
Decisions (with alternatives and why), Implementation steps, Parameters,
Integration risks, Experiment milestones, Acceptance criteria, Open questions.`

// WritePaper produces the main research report.
func WritePaper(
	ctx context.Context,
	plan records.ResearchPlan,
	analysis map[string]any,
	store *evidence.Store,
	client llm.Client,
	audience string,
	maxPages int,
) (string, error) {
	user := fmt.Sprintf(
		"Instruction:\n%s\n\nAudience: %s\nLength: at most %d pages of Markdown.\n\n"+
			"Analysis:\n%s\n\nEvidence:\n%s",
		plan.Instruction, audience, maxPages, analysisMD(analysis), store.ToMarkdown(),
	)
	return completeNonEmpty(ctx, client, PaperSystem, user, "research report")
}

// WriteBrief produces the implementation brief.
func WriteBrief(
	ctx context.Context,
	plan records.ResearchPlan,
	analysis map[string]any,
	decisions []records.Decision,
	store *evidence.Store,
	client llm.Client,
) (string, error) {
	user := fmt.Sprintf(
		"Instruction:\n%s\n\nAnalysis:\n%s\n\nProposed decisions:\n%s\n\nEvidence:\n%s",
		plan.Instruction, analysisMD(analysis), decisionsMD(decisions), store.ToMarkdown(),
	)
	return completeNonEmpty(ctx, client, BriefSystem, user, "implementation brief")
}

// completeNonEmpty retries an empty completion once, then fails instead of
// returning an empty deliverable.
func completeNonEmpty(
	ctx context.Context,
	client llm.Client,
	system, user string,
	deliverable string,
) (string, error) {
	// No fixed output cap: reasoning models can spend the entire budget on
	// hidden reasoning tokens before emitting any visible text.
	text, err := client.Complete(ctx, system, user, llm.CompletionOptions{})
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(text) != "" {
		return text, nil
	}
	retryUser := fmt.Sprintf(
		"%s\n\nYour previous response was empty. Return the complete Markdown "+
			"%s now, following every rule above.", user, deliverable,
	)
	text, err = client.Complete(ctx, system, retryUser, llm.CompletionOptions{})
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(text) == "" {
		return "", &llm.LLMError{Msg: fmt.Sprintf(
			"The model returned an empty %s twice; no output was saved. "+
				"Check the endpoint's output limit and model response.", deliverable,
		)}
	}
	return text, nil
}

func analysisMD(analysis map[string]any) string {
	keys := []string{
		"landscape", "paper_analyses", "comparisons", "research_proposal",
		"agreements", "disagreements", "non_comparable_results",
		"implementation_implications", "algorithm", "results", "limitations", "gaps",
	}
	parts := []string{}
	for _, key := range keys {
		if rendered, ok := renderAnalysisValue(analysis[key]); ok {
			parts = append(parts, fmt.Sprintf("## %s\n%s", key, rendered))
		}
	}
	if contradictions, ok := analysis["contradictions"].([]any); ok && len(contradictions) > 0 {
		parts = append(parts, "## contradictions\n"+joinValues(contradictions))
	}
	return strings.Join(parts, "\n\n")
}

func renderAnalysisValue(value any) (string, bool) {
	switch typed := value.(type) {
	case nil:
		return "", false
	case string:
		if typed == "" {
			return "", false
		}
		return typed, true
	case []any:
		if len(typed) == 0 {
			return "", false
		}
		allStrings := true
		for _, item := range typed {
			if _, ok := item.(string); !ok {
				allStrings = false
				break
			}
		}
		if allStrings {
			lines := make([]string, 0, len(typed))
			for _, item := range typed {
				lines = append(lines, "- "+item.(string))
			}
			return strings.Join(lines, "\n"), true
		}
		return "```json\n" + indentJSON(typed) + "\n```", true
	case map[string]any:
		if len(typed) == 0 {
			return "", false
		}
		return "```json\n" + indentJSON(typed) + "\n```", true
	default:
		return fmt.Sprint(typed), true
	}
}

func joinValues(values []any) string {
	lines := make([]string, 0, len(values))
	for _, value := range values {
		lines = append(lines, fmt.Sprintf("- %v", value))
	}
	return strings.Join(lines, "\n")
}

func indentJSON(value any) string {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return fmt.Sprint(value)
	}
	return string(data)
}

func decisionsMD(decisions []records.Decision) string {
	lines := []string{}
	for _, decision := range decisions {
		var cites strings.Builder
		for _, id := range decision.EvidenceIDs {
			cites.WriteString("[" + id + "] ")
		}
		lines = append(lines, strings.TrimRight(
			fmt.Sprintf("- %s: %s %s", decision.Topic, decision.Decision, cites.String()), " ",
		))
		if len(decision.Alternatives) > 0 {
			lines = append(lines, "  alternatives: "+strings.Join(decision.Alternatives, ", "))
		}
		if decision.Rationale != "" {
			lines = append(lines, "  rationale: "+decision.Rationale)
		}
	}
	return strings.Join(lines, "\n")
}
