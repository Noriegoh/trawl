import json

import pytest

from trawl.analyst import AnalysisResponseError, ANALYST_REPAIR_SYSTEM, analyze
from trawl.evidence import EvidenceStore
from trawl.llm import ResponsesClient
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
            "experiment_plan": {
                "baselines": ["A CPU reference implementation."],
                "ablations": ["Remove the proposed optimization."],
                "metrics": ["Runtime and numerical error."],
                "datasets_or_inputs": ["A synthetic benchmark scene."],
                "milestones": [
                    {"phase": "prototype", "goal": "Reproduce the baseline.",
                     "exit_criteria": "Baseline output is validated."}
                ],
                "acceptance_criteria": ["No worse error and lower runtime."],
                "compute_and_data_needs": ["One GPU."],
            },
            "proposal_critique": {
                "weaknesses": ["The evidence is from a different regime."],
                "missing_evidence": ["A directly comparable paper was not found."],
                "what_would_change_the_design": ["A paper with incompatible assumptions."],
            },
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

        def complete(self, system, user, max_output_tokens=4096):
            assert "analysis stage" in system
            assert "Full-text method and results." in user
            assert max_output_tokens is None
            return json.dumps({"landscape": json.dumps(_analysis(paper.id))})

    result = analyze(plan, EvidenceStore(), NestedResponse(), [paper])

    assert result["paper_analyses"][0]["paper_id"] == paper.id
    assert result["research_proposal"]["algorithm_steps"] == ["Apply the supported method."]


def test_analyze_requests_responses_json_mode(monkeypatch):
    plan, paper = _inputs()
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            assert exc_type is None and exc_value is None and traceback is None
            return False

        def read(self):
            return json.dumps({"output_text": json.dumps(_analysis(paper.id))}).encode()

    def fake_urlopen(request, timeout):
        assert timeout == 600
        seen["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ResponsesClient("https://subq.example/v1", "test-token", "model")

    analyze(plan, EvidenceStore(), client, [paper])

    assert seen["payload"]["text"] == {"format": {"type": "json_object"}}
    assert "max_output_tokens" not in seen["payload"]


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

        def complete(self, system, user, max_output_tokens=4096):
            assert "Paper corpus:" in user
            assert max_output_tokens is None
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

        def complete(self, system, user, max_output_tokens=4096):
            assert "analysis stage" in system
            assert "Full-text method and results." in user
            assert max_output_tokens is None
            return '{"landscape": "draft"}'

    with pytest.raises(AnalysisResponseError, match="repair attempt"):
        analyze(plan, EvidenceStore(), InvalidResponse(), [paper])
