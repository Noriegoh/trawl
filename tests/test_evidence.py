from trawl.evidence import EvidenceStore
from trawl.records import Evidence, Source
from trawl.verifier import uncited_claims, verify_text


def _ev(url: str, claim: str, quote: str, topic: str = "t") -> Evidence:
    return Evidence(
        id="",
        claim=claim,
        quote=quote,
        source=Source(url=url, title="src", kind="arxiv"),
        topic=topic,
    )


def test_store_dedupes_identical_quote_and_url():
    store = EvidenceStore()
    assert store.add(_ev("https://a", "rope scales attention", "rope scales attention positions"))
    assert not store.add(_ev("https://a", "rope scales attention", "rope scales attention positions"))
    assert len(store) == 1


def test_store_counts_unique_sources():
    store = EvidenceStore()
    store.add(_ev("https://a", "c1", "q1"))
    store.add(_ev("https://a", "c2", "q2"))
    store.add(_ev("https://b", "c3", "q3"))
    assert len(store) == 3
    assert store.source_count() == 2


def test_contradiction_heuristic_flags_opposed_claims():
    store = EvidenceStore()
    store.add(_ev("https://a", "the method improves accuracy on benchmarks", "q1"))
    store.add(_ev("https://b", "the method does not improve accuracy on benchmarks", "q2"))
    assert len(store.contradictions()) == 1


def test_verify_removes_unknown_citations():
    store = EvidenceStore()
    store.add(_ev("https://a", "c", "q"))
    valid = next(iter(store)).id
    text = f"Supported claim [{valid}]. Unsupported claim [Edeadbeef00]."
    cleaned, problems = verify_text(text, store)
    assert valid in cleaned
    assert "Edeadbeef00" not in cleaned
    assert len(problems) == 1


def test_uncited_claims_counts_long_uncited_sentences():
    text = "This sentence makes a long substantive claim about the method without citing anything at all."
    assert uncited_claims(text) == 1
