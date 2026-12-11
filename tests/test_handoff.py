from pathlib import Path

import pytest

from trawl import handoff
from trawl.evidence import EvidenceStore
from trawl.records import Decision, Evidence, Source


def _store() -> EvidenceStore:
    store = EvidenceStore()
    store.add(Evidence(
        id="", claim="rope scales", quote="rope scales positions",
        source=Source(url="https://arxiv.org/abs/1", title="rope", kind="arxiv"),
    ))
    return store


def _decisions(store: EvidenceStore) -> list[Decision]:
    eid = next(iter(store)).id
    return [
        Decision(id="D1", topic="scaling", decision="use linear interpolation",
                 alternatives=["ntk"], rationale="cheap", evidence_ids=[eid, "Emissing000"]),
        Decision(id="D2", topic="base", decision="keep base 10000",
                 alternatives=[], rationale="default", evidence_ids=[]),
    ]


def test_build_handoff_resolves_sources_and_drops_unknown_evidence():
    store = _store()
    items = handoff.build_handoff("instr", _decisions(store), store)
    assert items[0].sources == ["https://arxiv.org/abs/1"]
    assert "Emissing000" not in items[0].evidence
    assert items[1].status == "proposed"


def test_handoff_roundtrip_and_status_updates(tmp_path: Path):
    store = _store()
    path = tmp_path / "handoff.json"
    handoff.save(path, "instr", handoff.build_handoff("instr", _decisions(store), store))

    instruction, items = handoff.load(path)
    assert instruction == "instr"
    assert [i.id for i in items] == ["D1", "D2"]
    assert path.with_suffix(".md").exists()

    item = handoff.set_status(path, "D1", "approved", note="ship it")
    assert item.status == "approved" and item.note == "ship it"

    _, reloaded = handoff.load(path)
    assert reloaded[0].status == "approved"


def test_handoff_rejects_bad_status_and_unknown_id(tmp_path: Path):
    store = _store()
    path = tmp_path / "handoff.json"
    handoff.save(path, "instr", handoff.build_handoff("instr", _decisions(store), store))
    with pytest.raises(ValueError):
        handoff.set_status(path, "D1", "maybe")
    with pytest.raises(KeyError):
        handoff.set_status(path, "D99", "approved")
