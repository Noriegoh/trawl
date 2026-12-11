"""Verifier: the anti-slop gate.

Every citation marker in generated text must resolve to an evidence ID,
and every cited ID must exist in the store. Unsupported markers are
removed or replaced so no claim survives without a source.
"""

from __future__ import annotations

import re

from .evidence import EvidenceStore

CITATION = re.compile(r"\[(E[0-9a-f]{10})\]")
WORD = re.compile(r"[a-z0-9]{3,}")
STOPWORDS = {
    "about", "after", "also", "and", "are", "because", "been", "before", "being",
    "between", "but", "can", "could", "does", "during", "each", "from", "have",
    "into", "its", "may", "more", "most", "not", "our", "over", "such", "than",
    "that", "the", "their", "then", "there", "these", "this", "those", "through",
    "under", "use", "using", "was", "were", "which", "while", "with", "would",
}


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


def citation_support_issues(text: str, store: EvidenceStore) -> list[str]:
    """Flag citations whose evidence has little lexical overlap with the claim.

    This is a conservative warning heuristic, not semantic proof. It makes
    obviously mismatched citations visible without pretending to replace
    expert verification.
    """
    issues: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith(("#", "```")):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            ids = CITATION.findall(sentence)
            if not ids:
                continue
            claim_words = _content_words(CITATION.sub("", sentence))
            if len(claim_words) < 3:
                continue
            supported = False
            for evidence_id in ids:
                evidence = store.get(evidence_id)
                if evidence is None:
                    continue
                evidence_words = _content_words(f"{evidence.claim} {evidence.quote}")
                overlap = claim_words & evidence_words
                required = 1 if len(claim_words) <= 5 else 2
                if len(overlap) >= required:
                    supported = True
                    break
            if not supported:
                short = sentence.strip().replace("\n", " ")[:100]
                issues.append(
                    f"line {line_number}: citation has weak term overlap with claim: {short}"
                )
    return issues


def _content_words(text: str) -> set[str]:
    return {
        word for word in WORD.findall(text.lower())
        if word not in STOPWORDS
    }
