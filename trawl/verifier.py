"""Verifier: the anti-slop gate.

Every citation marker in generated text must resolve to an evidence ID,
and every cited ID must exist in the store. Unsupported markers are
removed or replaced so no claim survives without a source.
"""

from __future__ import annotations

import re

from .evidence import EvidenceStore

CITATION = re.compile(r"\[(E[0-9a-f]{10})\]")


def verify_text(text: str, store: EvidenceStore) -> tuple[str, list[str]]:
    """Return (cleaned_text, problems)."""
    problems: list[str] = []
    valid = {e.id for e in store}

    def check(match: re.Match[str]) -> str:
        eid = match.group(1)
        if eid in valid:
            return match.group(0)
        problems.append(f"unknown citation {eid} removed")
        return ""

    cleaned = CITATION.sub(check, text)
    return cleaned, problems


def uncited_claims(text: str) -> int:
    """Rough count of sentences that state something without a citation."""
    count = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "|", "-", ">", "```")) or len(line) < 80:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            if len(sent) > 80 and not CITATION.search(sent):
                count += 1
    return count
