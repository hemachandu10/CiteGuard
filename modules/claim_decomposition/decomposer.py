"""Offline-capable atomic claim decomposition wrapper preserving Stage 3A output."""

from __future__ import annotations

import re
from typing import Any

from modules.claim_identification.claim_processor import (
    _citations_for_sentence,
    _rule_based_metadata_exclusion,
)

# Split compound factual sentences cleanly at coordinating conjunctions or
# semicolons only when both sides look like independent clauses (contain a verb
# or factual value and sufficient words).
_SPLIT_PATTERNS = [
    re.compile(r"\s*;\s+(?=[A-Z0-9a-z])"),
    re.compile(
        r",?\s+\b(?:whereas|while|however|moreover|furthermore|in contrast|additionally)\b\s+",
        re.IGNORECASE,
    ),
    re.compile(
        r",\s+\band\s+(?=(?:the|a|an|it|they|this|these|our|their|models?|methods?|patients?|participants?|studies|results?|accuracy|treatment|drug)\b|[A-Z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s+\band\s+(?=(?:performed|achieved|reduced|increased|improved|decreased|showed|demonstrated|reported|found|evaluated|used|caused|associated|outperformed)\b)",
        re.IGNORECASE,
    ),
]

_TRAILING_CITE_RE = re.compile(
    r"(\s*(?:\[\d+(?:\s*[-–,]\s*\d+)*\]|\([A-Z][A-Za-z'’-]+(?:\s+et\s+al\.)?,?\s*(?:19|20)\d{2}[a-z]?\)|\((?:\d+(?:\s*[-–,]\s*\d+)*)\))\s*[.,;:]?)$"
)
_MARKER_RE = re.compile(
    r"\[\d+(?:\s*[-–,]\s*\d+)*\]|\([A-Z][A-Za-z'’-]+(?:\s+et\s+al\.)?,?\s*(?:19|20)\d{2}[a-z]?\)|\b[A-Z][A-Za-z'’-]+(?:\s+et\s+al\.)?\s*\((?:19|20)\d{2}[a-z]?\)"
)
_SUBJECT_RE = re.compile(
    r"^([A-Z][A-Za-z0-9\-']*(?:\s+[A-Za-z0-9\-']+){0,4})\s+(?:achieved|reported|showed|demonstrated|found|reduced|increased|improved|decreased|performed|evaluated|used|caused|outperformed|was|were|is|are|had|has|have)\b"
)
_VERB_HEAD_RE = re.compile(
    r"^(?:performed|achieved|reduced|increased|improved|decreased|showed|demonstrated|reported|found|evaluated|used|caused|associated|outperformed)\b",
    re.IGNORECASE,
)


def decompose_sentence_offline(sentence_text: str) -> list[str]:
    """Deterministically split compound sentences into atomic-like clauses.

    Preserves numbers, percentages, units, qualifiers, and inline citations.
    Never fabricates new facts. If no clean split is found, returns the
    original sentence unchanged.
    """
    text = re.sub(r"\s+", " ", (sentence_text or "")).strip()
    if not text:
        return []
    if len(text.split()) < 8:
        return [text]

    # Preserve a trailing citation that applies to the whole sentence so we do
    # not silently strip it off during splitting; attribution handles scoping.
    trailing_cite = ""
    trailing_match = _TRAILING_CITE_RE.search(text)
    core = text
    if trailing_match and len(text[: trailing_match.start()].split()) >= 5:
        trailing_cite = trailing_match.group(1).strip().rstrip(".,;:")
        core = text[: trailing_match.start()].strip()

    # Check whether the sentence starts with a subject we can carry into
    # coordinated verb clauses ("Model X achieved 98% ... and performed ...").
    # Do not propagate a subject from an earlier sentence across a period.
    if re.search(r"\.\s+(?:\[\d+\]|[A-Z])", core):
        subject = ""
    else:
        subject_match = _SUBJECT_RE.match(core)
        subject = subject_match.group(1).strip() if subject_match else ""

    parts = [core]
    for pattern in _SPLIT_PATTERNS:
        next_parts: list[str] = []
        for part in parts:
            pieces = [p.strip(" ,;") for p in pattern.split(part) if p.strip(" ,;")]
            if len(pieces) > 1 and all(len(p.split()) >= 3 for p in pieces):
                next_parts.extend(pieces)
            else:
                next_parts.append(part)
        parts = next_parts

    if len(parts) <= 1:
        return [text]

    # Re-attach inferred subject only for verb-initial sibling clauses.
    normalized_claims: list[str] = []
    for idx, part in enumerate(parts):
        clause = part.strip()
        if idx > 0 and subject and _VERB_HEAD_RE.match(clause):
            clause = f"{subject} {clause}"
        if not clause.endswith((".", "!", "?")):
            clause = clause + "."
        # Keep trailing citation visible on clauses that don't already contain one.
        if trailing_cite and not _MARKER_RE.search(clause):
            # Put citation before trailing period for clarity & traceability.
            clause = clause[:-1] + f" {trailing_cite}."
        normalized_claims.append(clause)

    return normalized_claims


def ensure_atomic_claims(
    stage2_result: dict[str, Any],
    *,
    sentence_limit: int | None = None,
    prefer_stage3a: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Return atomic claims from Stage 3A if available, else offline decomposition.

    Returns (atomic_claims, source_label) where source_label is either
    'stage3a_llm' or 'offline_heuristic_decomposer'.
    """
    existing = stage2_result.get("claim_processing")
    if prefer_stage3a and isinstance(existing, dict) and existing.get("atomic_claims"):
        claims = [dict(c) for c in existing["atomic_claims"]]
        if sentence_limit:
            allowed_ids = list(
                dict.fromkeys(c.get("original_sentence_id") for c in claims)
            )[:sentence_limit]
            allowed_set = set(allowed_ids)
            claims = [c for c in claims if c.get("original_sentence_id") in allowed_set]
        return claims, "stage3a_llm"

    sentences = stage2_result.get("sentences", [])
    if sentence_limit:
        sentences = sentences[:sentence_limit]

    atomic_claims: list[dict[str, Any]] = []
    for sentence in sentences:
        if _rule_based_metadata_exclusion(sentence, stage2_result):
            continue
        sent_id = sentence["sentence_id"]
        markers, ref_ids = _citations_for_sentence(stage2_result, sent_id)
        pieces = decompose_sentence_offline(sentence.get("text", ""))
        for piece in pieces:
            atomic_claims.append(
                {
                    "atomic_claim_id": f"AC{len(atomic_claims) + 1:06d}",
                    "original_sentence_id": sent_id,
                    "original_sentence": sentence.get("text", ""),
                    "atomic_claim_text": piece,
                    "page_number": sentence.get("page_number"),
                    "paragraph_id": sentence.get("paragraph_id"),
                    "original_citation_markers": list(markers),
                    "candidate_reference_ids": list(ref_ids),
                    "claim_identification_status": "offline_candidate",
                    "claim_type": None,
                    "decomposition_source": "offline_heuristic_decomposer",
                    "processing_warnings": [],
                }
            )
    return atomic_claims, "offline_heuristic_decomposer"
