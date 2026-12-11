import json

import pytest

from trawl.analyst import AnalysisResponseError, ANALYST_REPAIR_SYSTEM, analyze
from trawl.evidence import EvidenceStore
from trawl.records import PaperDocument, ResearchPlan, Source, SubQuestion


def _analysis(paper_id: str) -> dict:
    return {
        "landscape": "The paper studies a directly relevant method.",
        "algorithm": "Apply the method in the stated sequence.",
        "results": "The paper reports a measured result.",
        "limitations": "The evaluation is limited to the reported setup.",
        "contradictions": [],
        "paper_analyses": [
            {
                "paper_id": paper_id,
                "title": "A relevant paper",
                "relevance": "direct",
                "relevance_reason": "It addresses the requested problem.",
                "research_question": "How does the method work?",
                "method": "A source-grounded method.",
                "assumptions": [],
                "algorithm_steps": ["Apply the method."],
                "experimental_setup": "The reported setup.",
                "reported_results": "A reported result.",
                "limitations": [],
                "evidence_ids": [],
            }
        ],
        "comparisons": [],
        "agreements": [],
        "disagreements": [],
        "non_comparable_results": [],
        "implementation_implications": [],
        "decisions": [],
        "gaps": [],
        "research_proposal": {
            "confidence": "medium",
            "thesis": "Build a candidate system from the supported method.",
            "components": [],
            "algorithm_steps": ["Apply the supported method."],
            "design_choices": [],
            "testable_hypotheses": ["The candidate improves the target metric."],
            "validation_plan": ["Compare against a baseline."],
            "integration_risks": [],
            "unsupported_assumptions": [],
        },
    }


def _inputs():
    paper = PaperDocument(
        id="P123",
        source=Source(url="https://example.test/paper", title="A relevant paper", kind="arxiv"),
        abstract="An abstract.",
        full_text="[page 1]\nFull-text method and results.",
        page_count=1,
        text_status="full_text",
    )
    plan = ResearchPlan("build a research-grounded system", [SubQuestion("Q1", "method")], [])
    return plan, paper


def test_analyze_recovers_valid_json_nested_in_landscape():
    plan, paper = _inputs()

    class NestedResponse:
        model = "test"

        def complete(self, system, user, max_tokens=4096):
            assert "analysis stage" in system
            assert "Full-text method and results." in user
            assert max_tokens == 9000
            return json.dumps({"landscape": json.dumps(_analysis(paper.id))})

    result = analyze(plan, EvidenceStore(), NestedResponse(), [paper])

    assert result["paper_analyses"][0]["paper_id"] == paper.id
    assert result["research_proposal"]["algorithm_steps"] == ["Apply the supported method."]


def test_analyze_retries_incomplete_analysis_once():
    plan, paper = _inputs()

    class RepairingResponse:
        model = "test"

        def __init__(self):
            self.systems = []
            self.responses = [
                json.dumps(
                    {
                        "landscape": '{"landscape": "incomplete nested JSON',
                        "paper_analyses": [],
                        "comparisons": [],
                    }
                ),
                json.dumps(_analysis(paper.id)),
            ]

        def complete(self, system, user, max_tokens=4096):
            assert "Paper corpus:" in user
            assert max_tokens == 9000
            self.systems.append(system)
            return self.responses.pop(0)

    llm = RepairingResponse()
    result = analyze(plan, EvidenceStore(), llm, [paper])

    assert result["paper_analyses"][0]["paper_id"] == paper.id
    assert len(llm.systems) == 2
    assert llm.systems[1] == ANALYST_REPAIR_SYSTEM


def test_analyze_fails_explicitly_after_invalid_response_and_repair():
    plan, paper = _inputs()

    class InvalidResponse:
        model = "test"

        def complete(self, system, user, max_tokens=4096):
            assert "analysis stage" in system
            assert "Full-text method and results." in user
            assert max_tokens == 9000
            return '{"landscape": "draft"}'

    with pytest.raises(AnalysisResponseError, match="repair attempt"):
        analyze(plan, EvidenceStore(), InvalidResponse(), [paper])
