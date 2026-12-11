import json
import logging
from pathlib import Path

import pytest

from trawl.analyst import analyze
from trawl.evidence import EvidenceStore
from trawl.papers import collect_papers, save_corpus
from trawl.records import Evidence, PaperDocument, ResearchPlan, Source, SubQuestion
from trawl.scouts import pdf


PAGE_ONE = (
    "Rotary position embeddings rotate query and key vectors to encode relative "
    "positions. This method supports transformer attention and long context."
)
PAGE_TWO = (
    "The experiment evaluates long-context retrieval on several benchmark tasks. "
    "Results show improved accuracy over the tested baseline."
)


def _store_with_arxiv() -> EvidenceStore:
    store = EvidenceStore()
    store.add(
        Evidence(
            id="",
            claim="Rotary position embeddings encode positions",
            quote="Rotary position embeddings encode positions in transformer models.",
            topic="rotary",
            source=Source(
                url="https://arxiv.org/abs/2401.00001",
                title="RoPE for Long Context",
                kind="arxiv",
                authors=["A. Researcher"],
                year="2024",
                snippet="Abstract about rotary position embeddings and long context.",
                pdf_url="https://arxiv.org/pdf/2401.00001",
            ),
        )
    )
    return store


def test_collect_papers_downloads_full_text_and_adds_page_grounded_evidence(monkeypatch):
    monkeypatch.setattr("trawl.papers.fetch_pdf", lambda *_args, **_kwargs: b"fake pdf")
    monkeypatch.setattr(pdf, "_pdf_pages", lambda _data: [PAGE_ONE, PAGE_TWO])
    store = _store_with_arxiv()

    papers, errors = collect_papers(store, [], "rotary position embeddings long context", 3)

    assert not errors
    assert len(papers) == 1
    assert papers[0].text_status == "full_text"
    assert papers[0].page_count == 2
    assert "[page 1]" in papers[0].full_text
    assert "[page 2]" in papers[0].full_text
    page_evidence = [item for item in store if item.page is not None]
    assert {item.page for item in page_evidence} == {1, 2}
    assert all(item.source.url == papers[0].source.url for item in page_evidence)


def test_no_open_access_pdf_is_marked_abstract_only():
    store = EvidenceStore()
    source = Source(
        url="https://www.semanticscholar.org/paper/1",
        title="Closed paper",
        kind="semantic_scholar",
        snippet="Abstract contains rotary position embedding results.",
    )
    store.add(Evidence(id="", claim=source.snippet, quote=source.snippet, source=source))

    papers, errors = collect_papers(store, [], "rotary position embedding", 2)

    assert len(papers) == 1
    assert papers[0].text_status == "abstract_only"
    assert papers[0].full_text == ""
    assert len(errors) == 1
    assert "no open-access PDF URL" in errors[0]


def test_analyst_receives_full_paper_text_and_page_evidence():
    class CaptureLLM:
        model = "capture"
        prompt = ""

        def complete(self, system, user, max_output_tokens=4096):
            self.prompt = user
            return json.dumps(
                {
                    "landscape": "comparison",
                    "paper_analyses": [
                        {
                            "paper_id": "P123",
                            "title": "RoPE for Long Context",
                            "relevance": "direct",
                            "relevance_reason": "It addresses the research topic.",
                            "research_question": "How do rotary embeddings encode positions?",
                            "method": "Rotary position embeddings",
                            "assumptions": [],
                            "algorithm_steps": ["Rotate query and key vectors."],
                            "experimental_setup": "Long-context evaluation.",
                            "reported_results": "Results show improved accuracy.",
                            "limitations": [],
                            "evidence_ids": [],
                        }
                    ],
                    "comparisons": [],
                    "decisions": [],
                    "gaps": [],
                    "algorithm": "Rotate query and key vectors.",
                    "results": "",
                    "limitations": "",
                    "contradictions": [],
                    "agreements": [],
                    "disagreements": [],
                    "non_comparable_results": [],
                    "implementation_implications": [],
                    "research_proposal": {
                        "confidence": "medium",
                        "thesis": "Use rotary position embeddings for the tested context.",
                        "components": [],
                        "algorithm_steps": ["Rotate query and key vectors."],
                        "design_choices": [],
                        "testable_hypotheses": [],
                        "validation_plan": ["Evaluate long-context retrieval."],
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

    store = _store_with_arxiv()
    source = next(iter(store)).source
    store.add(
        Evidence(
            id="",
            claim=PAGE_ONE,
            quote=PAGE_ONE,
            source=source,
            topic="rotary",
            page=1,
        )
    )
    paper = PaperDocument(
        id="P123",
        source=source,
        abstract=source.snippet,
        full_text=f"[page 1]\n{PAGE_ONE}\n\f\n[page 2]\n{PAGE_TWO}",
        page_count=2,
        text_status="full_text",
    )
    llm = CaptureLLM()

    result = analyze(
        ResearchPlan("rotary position embeddings", [SubQuestion("Q1", "method")], []),
        store,
        llm,
        [paper],
    )

    assert result["landscape"] == "comparison"
    assert "### P123: RoPE for Long Context" in llm.prompt
    assert PAGE_TWO in llm.prompt
    assert "page 1" in llm.prompt.lower()
    assert "> - page 1" in store.to_markdown()


def test_corpus_persists_full_text_and_status(tmp_path: Path):
    source = Source(url="file:///paper.pdf", title="local", kind="pdf")
    paper = PaperDocument(
        "P1", source, "", "[page 1]\nfull text", 1, "full_text",
        parser_warnings=["duplicate MediaBox"],
    )

    save_corpus(tmp_path, [paper])

    data = json.loads((tmp_path / "papers.json").read_text(encoding="utf-8"))
    assert data[0]["text_status"] == "full_text"
    assert data[0]["full_text"] == paper.full_text
    assert data[0]["parser_warnings"] == ["duplicate MediaBox"]
    assert "P1: local" in (tmp_path / "papers.md").read_text(encoding="utf-8")


def test_invalid_pdf_header_fails_before_parser_warnings():
    with pytest.raises(ValueError, match="missing PDF header"):
        pdf._pdf_pages(b"\n\n\n\n\n")

    with pytest.raises(ValueError, match="missing EOF marker"):
        pdf._pdf_pages(b"%PDF-1.7\nincomplete")


def test_pdf_parser_warnings_are_captured_for_the_run_report(monkeypatch, caplog):
    def fake_pages(_data):
        logging.getLogger("pypdf._reader").warning("duplicate MediaBox")
        return [PAGE_ONE]

    monkeypatch.setattr(pdf, "_pdf_pages", fake_pages)
    paper = pdf.read_document(
        b"test",
        Source(url="file:///paper.pdf", title="local", kind="pdf"),
        "",
    )

    assert paper.parser_warnings == ["duplicate MediaBox"]
    assert "duplicate MediaBox" not in caplog.text


def test_oversized_pdf_is_explicitly_marked_truncated(monkeypatch):
    monkeypatch.setattr(pdf, "_pdf_pages", lambda _data: ["x" * 20, "later page"])
    paper = pdf.read_document(
        b"pdf",
        Source(url="file:///paper.pdf", title="large", kind="pdf"),
        "",
        max_chars=10,
    )
    assert paper.text_status == "truncated"
    assert paper.page_count == 2
    assert "x" * 10 in paper.full_text
    assert "[page 2]" not in paper.full_text
