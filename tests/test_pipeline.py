import json
import re

import pytest

from trawl.llm import LLMError
from trawl.pipeline import RunConfig, run
from trawl.pipeline import _ground_analysis
from trawl.planner import make_plan
from trawl.records import Evidence, PaperDocument, Source


class FakeLLM:
    """Deterministic scripted model for pipeline tests."""

    model = "fake"

    def __init__(self, gaps: bool = False) -> None:
        self.calls: list[str] = []
        self.users: list[str] = []
        self.gaps = gaps
        self.analyses = 0

    def complete(
        self, system: str, user: str, max_output_tokens: int | None = 4096
    ) -> str:
        self.calls.append(system[:40])
        self.users.append(user)
        if "planning stage" in system and "follow-up round" not in system:
            return json.dumps(
                {
                    "sub_questions": [{"question": "what is rope", "rationale": "core"}],
                    "success_criteria": ["cite evidence"],
                }
            )
        if "follow-up round" in system:
            return json.dumps(
                {"sub_questions": [{"question": "rope extrapolation limits", "rationale": "gap"}]}
            )
        if "analysis stage" in system:
            self.analyses += 1
            gaps = ["extrapolation beyond training length"] if self.gaps and self.analyses == 1 else []
            paper_ids = re.findall(r"^### (P[^:]+):", user, re.MULTILINE)
            return json.dumps(
                {
                    "landscape": "small landscape",
                    "algorithm": "scale positions",
                    "results": "",
                    "limitations": "",
                    "contradictions": [],
                    "paper_analyses": [
                        {
                            "paper_id": paper_id,
                            "title": "test paper",
                            "relevance": "direct",
                            "relevance_reason": "test relevance",
                            "research_question": "test question",
                            "method": "test method",
                            "assumptions": [],
                            "algorithm_steps": ["test step"],
                            "experimental_setup": "test setup",
                            "reported_results": "test results",
                            "limitations": [],
                            "evidence_ids": [],
                        }
                        for paper_id in paper_ids
                    ],
                    "comparisons": [],
                    "agreements": [],
                    "disagreements": [],
                    "non_comparable_results": [],
                    "implementation_implications": [],
                    "decisions": [
                        {"topic": "scaling", "decision": "use rope", "alternatives": [],
                         "rationale": "cheap", "evidence_ids": []}
                    ],
                    "gaps": gaps,
                    "research_proposal": {
                        "confidence": "low",
                        "thesis": "Scale positions as the initial implementation.",
                        "components": [],
                        "algorithm_steps": ["Scale positions before attention."],
                        "design_choices": [],
                        "testable_hypotheses": [],
                        "validation_plan": ["Compare long-context accuracy."],
                        "integration_risks": [],
                        "unsupported_assumptions": [],
                        "experiment_plan": {
                            "baselines": ["test baseline"],
                            "ablations": ["test ablation"],
                            "metrics": ["test metric"],
                            "datasets_or_inputs": ["test input"],
                            "milestones": [
                                {"phase": "test", "goal": "test", "exit_criteria": "test"}
                            ],
                            "acceptance_criteria": ["test criterion"],
                            "compute_and_data_needs": ["test compute"],
                        },
                        "proposal_critique": {
                            "weaknesses": ["test weakness"],
                            "missing_evidence": ["test missing evidence"],
                            "what_would_change_the_design": ["test result"],
                        },
                    },
                }
            )
        return "A grounded section with no fake citations [Edeadbeef00]."


def test_planner_falls_back_on_garbage():
    class GarbageLLM:
        model = "test-garbage"

        def complete(self, system, user, max_output_tokens=4096):
            return "not json"

    plan = make_plan("anything", GarbageLLM())
    assert len(plan.sub_questions) >= 3


def test_pipeline_end_to_end_with_injected_test_model(tmp_path):
    # Inject a deterministic test model; production has no offline model backend.
    llm = FakeLLM()
    result = run(
        "what is rope",
        RunConfig(output_dir=tmp_path, sources=[], max_per_source=1),
        llm=llm,
    )
    assert (tmp_path / "paper.md").exists()
    assert (tmp_path / "brief.md").exists()
    assert (tmp_path / "evidence.json").exists()
    assert (tmp_path / "report.md").exists()
    assert len(result.decisions) == 1
    assert "Edeadbeef00" not in result.paper
    assert any("unknown citation" in p for p in result.problems)
    assert result.rounds == 1
    assert result.analysis["research_proposal"]["thesis"].startswith("Scale positions")
    assert '"thesis": "Scale positions as the initial implementation."' in llm.users[2]
    assert (tmp_path / "handoff.json").exists()
    assert (tmp_path / "handoff.md").exists()


def test_dig_deeper_adds_a_round_when_gaps_exist(tmp_path):
    llm = FakeLLM(gaps=True)
    result = run(
        "what is rope",
        RunConfig(output_dir=tmp_path, sources=[], max_per_source=1, depth=3),
        llm=llm,
    )
    # First analysis reports a gap -> one follow-up round; the second is clean.
    assert result.rounds == 2
    assert result.follow_ups == ["rope extrapolation limits"]
    assert len(result.plan.sub_questions) == 2
    assert llm.analyses == 2
    assert "Follow-up questions" in (tmp_path / "report.md").read_text(encoding="utf-8")


class EmptyFirstWriterLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.empty_writes = 1

    def complete(
        self, system: str, user: str, max_output_tokens: int | None = 4096
    ) -> str:
        if "writing stage" in system and self.empty_writes:
            self.empty_writes -= 1
            return "   \n"
        return super().complete(system, user, max_output_tokens)


class AlwaysEmptyWriterLLM(FakeLLM):
    def complete(
        self, system: str, user: str, max_output_tokens: int | None = 4096
    ) -> str:
        if "writing stage" in system:
            return ""
        return super().complete(system, user, max_output_tokens)


def test_empty_writer_output_is_retried_before_saving(tmp_path):
    llm = EmptyFirstWriterLLM()

    result = run(
        "what is rope",
        RunConfig(output_dir=tmp_path, sources=[], max_per_source=1, handoff=False),
        llm=llm,
    )

    assert llm.empty_writes == 0
    assert result.paper.strip()
    assert (tmp_path / "paper.md").read_text(encoding="utf-8").strip()


def test_empty_writer_output_fails_without_saving(tmp_path):
    with pytest.raises(LLMError, match="empty research report twice"):
        run(
            "what is rope",
            RunConfig(output_dir=tmp_path, sources=[], max_per_source=1, handoff=False),
            llm=AlwaysEmptyWriterLLM(),
        )

    assert not (tmp_path / "paper.md").exists()
    assert not (tmp_path / "brief.md").exists()


def test_no_handoff_flag_skips_files(tmp_path):
    result = run(
        "what is rope",
        RunConfig(output_dir=tmp_path, sources=[], max_per_source=1, handoff=False),
        llm=FakeLLM(),
    )
    assert result.handoff_path is None
    assert not (tmp_path / "handoff.json").exists()


def test_pipeline_persists_paper_corpus_and_analyzes_full_text(tmp_path, monkeypatch):
    source = Source(
        url="https://arxiv.org/abs/2401.00001",
        title="RoPE paper",
        kind="arxiv",
        snippet="Abstract",
    )
    paper = PaperDocument(
        id="P123",
        source=source,
        abstract="Abstract",
        full_text="[page 1]\nFull-text algorithm details across the paper.",
        page_count=1,
        text_status="full_text",
    )

    def fake_collect(store, _pdfs, _instruction, _limit, existing=None):
        store.add(
            Evidence(
                id="", claim="algorithm details", quote="algorithm details",
                source=source, page=1,
            )
        )
        return [paper], []

    monkeypatch.setattr("trawl.pipeline.collect_papers", fake_collect)
    llm = FakeLLM()
    result = run(
        "rope",
        RunConfig(output_dir=tmp_path, sources=[], max_per_source=1, handoff=False),
        llm=llm,
    )

    assert result.papers == [paper]
    assert "Full-text algorithm details across the paper." in llm.users[1]
    assert (tmp_path / "papers.json").exists()
    assert (tmp_path / "papers.md").exists()
    assert (tmp_path / "analysis.json").exists()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Papers analyzed: 1 (1 full text" in report
    assert "- full_text: 1" in report


def test_unknown_analyst_citations_are_removed_before_writing():
    from trawl.evidence import EvidenceStore

    analysis, problems = _ground_analysis(
        {"landscape": "Claim [Edeadbeef00]", "gaps": []},
        EvidenceStore(),
    )
    assert analysis["landscape"] == "Claim "
    assert problems == ["unknown citation Edeadbeef00 removed"]
