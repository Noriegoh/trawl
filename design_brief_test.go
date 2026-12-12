package trawl

import (
	"strings"
	"testing"
)

func TestDesignBriefRendersProposalDecisions(t *testing.T) {
	analysis := map[string]any{
		"research_proposal": map[string]any{
			"confidence": "low",
			"thesis":     "Combine virtual pipes with a threshold closure.",
			"components": []any{
				map[string]any{
					"name":          "Flux solver",
					"mechanism":     "Semi-Lagrangian flux update.",
					"source_papers": []any{"P1"},
					"evidence_ids":  []any{"E1234567890"},
					"adaptation":    "Stabilized with a CFL clamp.",
					"compatibility": "Works on a grid.",
					"risks":         []any{"Instability at high dt."},
				},
			},
			"algorithm_steps": []any{"Compute flux.", "Apply erosion."},
			"design_choices": []any{
				map[string]any{
					"choice": "Use virtual pipes", "basis": "reported finding",
					"rationale": "Conservative update.", "alternatives": []any{"Droplet erosion"},
					"evidence_ids": []any{"E1234567890"},
				},
			},
			"testable_hypotheses": []any{"Mass is conserved without rain."},
			"experiment_plan": map[string]any{
				"baselines": []any{"CPU reference"}, "ablations": []any{"No thermal"},
				"metrics": []any{"Mass residual"}, "datasets_or_inputs": []any{"64x64 scene"},
				"milestones": []any{
					map[string]any{"phase": "M1", "goal": "Parity", "exit_criteria": "max|d| < 1e-3"},
				},
				"acceptance_criteria":    []any{"CFL <= 1"},
				"compute_and_data_needs": []any{"One GPU"},
			},
			"proposal_critique": map[string]any{
				"weaknesses":                   []any{"Weak corpus."},
				"missing_evidence":             []any{"No GPU paper."},
				"what_would_change_the_design": []any{"A direct benchmark."},
			},
			"integration_risks":       []any{"Ping-pong mismatch."},
			"unsupported_assumptions": []any{"Abstract-only claims are accurate."},
		},
	}

	brief := DesignBrief(analysis)
	for _, want := range []string{
		"# Design brief",
		"**Confidence:** low",
		"Combine virtual pipes",
		"### 1. Flux solver",
		"Provenance: from P1; evidence [E1234567890]",
		"Use virtual pipes",
		"reported finding",
		"## Experiment plan",
		"M1",
		"## Proposal critique",
		"## Integration risks",
		"## Unsupported assumptions",
	} {
		if !strings.Contains(brief, want) {
			t.Fatalf("design brief missing %q:\n%s", want, brief)
		}
	}
}

func TestDesignBriefHandlesMissingProposal(t *testing.T) {
	brief := DesignBrief(map[string]any{"landscape": "nothing"})
	if !strings.Contains(brief, "No research proposal") {
		t.Fatalf("unexpected brief: %s", brief)
	}
}
