import time

from trawl.evidence import EvidenceStore
from trawl.records import Evidence, ResearchPlan, Source, SubQuestion
from trawl.scouts import is_relevant, relevance, top_sentences
from trawl.scouting import run_scouts
from trawl.verifier import citation_support_issues


def _ev(url: str, claim: str, quote: str) -> Evidence:
    return Evidence(
        id="",
        claim=claim,
        quote=quote,
        source=Source(url=url, title="paper", kind="arxiv"),
    )


def test_relevance_uses_whole_terms_not_substrings():
    terms = ["rope", "transformer", "long-context"]
    assert relevance("A rope method for long-context transformer models", terms) == 3
    assert relevance("A telescope is used by former students", terms) == 0
    assert is_relevant("A rope method for long-context transformer models", terms)
    assert not is_relevant("A rope telescope study of former students", terms)


def test_hyphenated_query_term_matches_spaces():
    assert relevance("long context models", ["long-context"]) == 1


def test_top_sentences_dedupes_repeated_sentences_and_ranks_relevance():
    sentence = "Rotary embeddings improve long-context transformer position handling."
    text = f"{sentence} {sentence} A loosely related transformer model was discussed elsewhere."
    selected = top_sentences(text, ["rotary", "long-context"], 3)
    assert selected[0] == sentence
    assert len(selected) == 1


def test_citation_support_flags_mismatched_source_but_accepts_related_claim():
    store = EvidenceStore()
    store.add(
        _ev(
            "https://a.example/paper",
            "Rotary embeddings rotate query and key vectors",
            "Rotary position embeddings apply rotations to query and key vectors.",
        )
    )
    evidence_id = next(iter(store)).id
    text = (
        f"Rotary embeddings rotate query vectors [{evidence_id}].\n"
        f"Solar panels generate electricity from sunlight [{evidence_id}]."
    )
    issues = citation_support_issues(text, store)
    assert len(issues) == 1
    assert "Solar panels" in issues[0]


def test_scouting_honors_evidence_limit_and_source_budget_deterministically(monkeypatch):
    def slow(question, _ctx):
        time.sleep(0.03)
        return [_ev("https://first.example/paper", f"first {i}", f"first evidence {i}") for i in range(3)]

    def fast(question, _ctx):
        return [_ev("https://second.example/paper", f"second {i}", f"second evidence {i}") for i in range(3)]

    monkeypatch.setattr("trawl.scouting.SCOUTS", {"slow": slow, "fast": fast})
    report = run_scouts(
        plan=ResearchPlan("rope", [SubQuestion("Q1", "rope")], []),
        enabled=["slow", "fast"],
        max_per_source=2,
        max_sources=1,
        workers=2,
    )
    assert len(report.store) == 2  # max_per_source is evidence-item count per scout/question
    assert report.store.source_count() == 1
    assert {e.source.url for e in report.store} == {"https://first.example/paper"}
