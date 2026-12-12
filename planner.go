// Research planning: turn an instruction into scoped sub-questions.
package trawl

import (
	"context"
	"fmt"

	"github.com/Noriegoh/trawl/internal/llm"
	"github.com/Noriegoh/trawl/internal/records"
)

// PlannerSystem prompts the planning stage.
const PlannerSystem = `You are the planning stage of a rigorous research agent.
Given an instruction, produce research questions that would let a reader
actually implement or evaluate the thing being asked about.
Be specific and technical. Prefer 3-6 questions.
Return ONLY JSON:
{"sub_questions": [{"question": "...", "rationale": "..."}],
 "success_criteria": ["..."]}`

// MakePlan asks the model for scoped questions, falling back to a
// deterministic plan when the output is unavailable or malformed.
func MakePlan(ctx context.Context, instruction string, client llm.Client) (records.ResearchPlan, error) {
	// No fixed output cap: reasoning models can spend the entire budget on
	// hidden reasoning tokens before emitting any visible text.
	raw, err := client.Complete(ctx, PlannerSystem, instruction, llm.CompletionOptions{})
	if err != nil {
		return records.ResearchPlan{}, err
	}
	parsed := ParseJSON(raw)
	if parsed == nil {
		return fallbackPlan(instruction), nil
	}
	questions := []records.SubQuestion{}
	if rawQuestions, ok := parsed["sub_questions"].([]any); ok {
		for _, rawQuestion := range rawQuestions {
			question, ok := rawQuestion.(map[string]any)
			if !ok {
				continue
			}
			text, _ := question["question"].(string)
			if text == "" {
				continue
			}
			rationale, _ := question["rationale"].(string)
			questions = append(questions, records.SubQuestion{
				ID:        fmt.Sprintf("Q%d", len(questions)+1),
				Question:  text,
				Rationale: rationale,
			})
		}
	}
	if len(questions) == 0 {
		return fallbackPlan(instruction), nil
	}
	return records.ResearchPlan{
		Instruction:     instruction,
		SubQuestions:    questions,
		SuccessCriteria: StringList(parsed["success_criteria"]),
	}, nil
}

func fallbackPlan(instruction string) records.ResearchPlan {
	short := instruction
	if len([]rune(short)) > 120 {
		short = string([]rune(short)[:120])
	}
	return records.ResearchPlan{
		Instruction: instruction,
		SubQuestions: []records.SubQuestion{
			{ID: "Q1", Question: fmt.Sprintf("What is the core method being asked about? (%s)", short)},
			{ID: "Q2", Question: "What algorithm or system does it describe, step by step?"},
			{ID: "Q3", Question: "What are the reported results, benchmarks and trade-offs?"},
			{ID: "Q4", Question: "What are the known failure modes and limitations?"},
			{ID: "Q5", Question: "What would a faithful implementation require?"},
		},
		SuccessCriteria: []string{"Every claim in the output cites evidence."},
	}
}
