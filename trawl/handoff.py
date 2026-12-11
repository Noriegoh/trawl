"""Autopilot handoff: turn proposed decisions into an actionable queue.

trawl never executes decisions itself. It packages them so that either a
human or an AI coding agent can act, and records approve/reject/implement
state back into ``handoff.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

from .evidence import EvidenceStore
from .records import Decision, HandoffItem

STATUSES = ("proposed", "approved", "rejected", "implemented")


def build_handoff(
    instruction: str, decisions: list[Decision], store: EvidenceStore
) -> list[HandoffItem]:
    items: list[HandoffItem] = []
    for d in decisions:
        evidence = [e for e in d.evidence_ids if store.get(e)]
        sources = list(dict.fromkeys(store.get(e).source.url for e in evidence if store.get(e)))
        items.append(
            HandoffItem(
                id=d.id or f"D{len(items) + 1}",
                topic=d.topic,
                action=d.decision,
                alternatives=d.alternatives,
                rationale=d.rationale,
                evidence=evidence,
                sources=sources,
            )
        )
    return items


def to_json(instruction: str, items: list[HandoffItem]) -> str:
    return json.dumps(
        {
            "instruction": instruction,
            "mode": "propose",  # trawl proposes; a human or agent executes
            "items": [item.__dict__ for item in items],
        },
        indent=2,
    )


def to_markdown(instruction: str, items: list[HandoffItem]) -> str:
    lines = [
        "# Autopilot handoff",
        "",
        f"**Instruction:** {instruction}",
        "",
        "trawl proposes these decisions. A human or an AI agent approves and "
        "executes them, then records the outcome.",
        "",
    ]
    if not items:
        lines.append("_No decisions were proposed from the evidence._")
        return "\n".join(lines)
    for item in items:
        cites = " ".join(f"[{e}]" for e in item.evidence) or "_no citations_"
        lines += [
            f"## {item.id} - {item.topic} ({item.status})",
            "",
            f"**Action:** {item.action}",
            "",
            f"**Rationale:** {item.rationale or 'n/a'}",
            "",
            f"**Evidence:** {cites}",
        ]
        if item.sources:
            lines.append("")
            lines += [f"- {url}" for url in item.sources]
        if item.alternatives:
            lines += ["", f"**Alternatives:** {', '.join(item.alternatives)}"]
        if item.note:
            lines += ["", f"**Note:** {item.note}"]
        lines.append("")
    return "\n".join(lines)


def load(path: Path) -> tuple[str, list[HandoffItem]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["instruction"], [HandoffItem(**item) for item in data["items"]]


def save(path: Path, instruction: str, items: list[HandoffItem]) -> None:
    path.write_text(to_json(instruction, items), encoding="utf-8")
    path.with_suffix(".md").write_text(to_markdown(instruction, items), encoding="utf-8")


def set_status(path: Path, item_id: str, status: str, note: str = "") -> HandoffItem:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    instruction, items = load(path)
    for item in items:
        if item.id == item_id:
            item.status = status
            if note:
                item.note = note
            save(path, instruction, items)
            return item
    raise KeyError(f"no handoff item {item_id!r}")
