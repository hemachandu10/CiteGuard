"""Contribution 2: Atomic claim–citation attribution with full traceability.

Prevents blindly assigning every citation in a sentence/paragraph to every
atomic claim. Preserves exact traceability:
sentence -> paragraph -> page -> citation marker -> bibliography reference -> atomic claim.
"""

from __future__ import annotations

import re
from typing import Any


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "as", "and",
    "or", "but", "that", "this", "these", "those", "it", "its", "they",
    "their", "which", "who", "also", "both", "than", "more", "less",
}


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9%]+", (text or "").lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _find_marker_spans(sentence: str, markers: list[str]) -> list[tuple[str, int, int]]:
    """Find character positions of citation markers inside the original sentence."""
    spans: list[tuple[str, int, int]] = []
    used_ranges: list[tuple[int, int]] = []
    for marker in markers:
        if not marker:
            continue
        start = 0
        while True:
            idx = sentence.find(marker, start)
            if idx == -1:
                break
            end = idx + len(marker)
            if not any(idx < u_end and end > u_start for u_start, u_end in used_ranges):
                spans.append((marker, idx, end))
                used_ranges.append((idx, end))
                break
            start = end
    spans.sort(key=lambda item: item[1])
    return spans


def _build_citation_lookup(
    stage2_result: dict[str, Any],
    sentence_id: str,
) -> list[dict[str, Any]]:
    """Return citation records associated with a specific sentence."""
    return [
        c
        for c in stage2_result.get("citations", [])
        if c.get("associated_sentence_id") == sentence_id
    ]


def _refs_for_markers(
    citations: list[dict[str, Any]],
    markers: list[str],
    stage2_result: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Map selected markers to reference IDs and full reference objects."""
    marker_set = set(markers)
    ref_ids: list[str] = []
    mapping_issues: list[str] = []
    for cite in citations:
        if cite.get("citation_marker") not in marker_set:
            continue
        status = cite.get("mapping_status", "")
        if status in ("unresolved", "ambiguous", "partially_mapped"):
            mapping_issues.append(
                f"{cite.get('citation_marker')} ({status})"
            )
        mapped = cite.get("mapped_reference_ids") or cite.get("reference_ids") or []
        for rid in mapped:
            if rid not in ref_ids:
                ref_ids.append(str(rid))

    ref_index = {
        str(r.get("reference_id")): r
        for r in stage2_result.get("references", [])
        if r.get("reference_id") is not None
    }
    matched_refs = [ref_index[rid] for rid in ref_ids if rid in ref_index]
    note = (
        "Citation mapping issue: " + ", ".join(mapping_issues)
        if mapping_issues
        else None
    )
    return ref_ids, matched_refs, note


def attribute_citations_to_atomic_claims(
    atomic_claims: list[dict[str, Any]],
    stage2_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach scoped citation markers, reference IDs, and traceability metadata.

    Attribution strategy (highest confidence first):
    1. EXPLICIT: The atomic claim text itself contains one or more known
       citation markers from its parent sentence.
    2. INFERRED_SINGLE: The parent sentence has exactly one citation marker
       (and it sits at sentence end or single-clause scope).
    3. INFERRED_SCOPED: Multiple citations exist in the parent sentence;
       segment the sentence at each citation marker and assign each marker
       whose preceding clause has the highest token overlap with the atomic
       claim (prevents assigning every citation to every claim).
    4. AMBIGUOUS: Multiple citations exist and overlap cannot cleanly pick one.
    5. UNCITED: No citation markers belong to the parent sentence.
    """
    enriched: list[dict[str, Any]] = []
    for claim in atomic_claims:
        record = dict(claim)
        sent_id = str(record.get("original_sentence_id", ""))
        original_sentence = str(record.get("original_sentence", ""))
        claim_text = str(record.get("atomic_claim_text", ""))

        citations = _build_citation_lookup(stage2_result, sent_id)
        sentence_markers = list(
            dict.fromkeys(
                [c.get("citation_marker", "") for c in citations if c.get("citation_marker")]
                or list(record.get("original_citation_markers") or [])
            )
        )

        attributed_markers: list[str] = []
        attribution_status = "UNCITED"
        uncertainty_reason: str | None = None

        if not sentence_markers:
            attributed_markers = []
            attribution_status = "UNCITED"
        else:
            # 1. Explicit markers embedded directly in the atomic claim text.
            explicit = [m for m in sentence_markers if m and m in claim_text]
            if explicit:
                attributed_markers = explicit
                attribution_status = "EXPLICIT"
            elif len(sentence_markers) == 1:
                # 2. Single citation marker in parent sentence.
                attributed_markers = [sentence_markers[0]]
                attribution_status = "INFERRED_SINGLE"
            else:
                # 3. Multiple markers: clause-scoped alignment via marker positions.
                spans = _find_marker_spans(original_sentence, sentence_markers)
                claim_tokens = _content_tokens(claim_text)
                if len(spans) >= 2 and claim_tokens:
                    best_score = 0.0
                    scored: list[tuple[float, str]] = []
                    prev_end = 0
                    for marker, m_start, m_end in spans:
                        clause_text = original_sentence[prev_end:m_start]
                        clause_tokens = _content_tokens(clause_text)
                        if clause_tokens:
                            overlap = len(claim_tokens & clause_tokens) / max(
                                1, len(clause_tokens)
                            )
                            claim_cov = len(claim_tokens & clause_tokens) / max(
                                1, len(claim_tokens)
                            )
                            score = 0.55 * overlap + 0.45 * claim_cov
                        else:
                            score = 0.0
                        scored.append((score, marker))
                        best_score = max(best_score, score)
                        prev_end = m_end

                    # Trailing text after last marker (e.g., narrative citation).
                    if best_score >= 0.25:
                        winners = [
                            marker
                            for score, marker in scored
                            if score >= best_score - 0.08 and score >= 0.25
                        ]
                        attributed_markers = list(dict.fromkeys(winners))
                        if len(attributed_markers) == 1:
                            attribution_status = "INFERRED_SCOPED"
                        else:
                            attribution_status = "AMBIGUOUS"
                            uncertainty_reason = (
                                "Multiple citation clauses overlap similarly with this atomic claim."
                            )
                    else:
                        attributed_markers = sentence_markers
                        attribution_status = "AMBIGUOUS"
                        uncertainty_reason = (
                            "Low lexical overlap between atomic claim and individual citation clauses."
                        )
                else:
                    attributed_markers = sentence_markers
                    attribution_status = "AMBIGUOUS"
                    uncertainty_reason = (
                        "Could not uniquely locate citation marker scopes in the parent sentence."
                    )

        ref_ids, matched_refs, mapping_note = _refs_for_markers(
            citations, attributed_markers, stage2_result
        )
        if mapping_note:
            uncertainty_reason = (
                f"{uncertainty_reason}; {mapping_note}"
                if uncertainty_reason
                else mapping_note
            )

        record["attributed_citation_markers"] = attributed_markers
        record["attributed_reference_ids"] = ref_ids
        record["attributed_references"] = [
            {
                "reference_id": r.get("reference_id"),
                "authors": r.get("authors"),
                "publication_year": r.get("publication_year"),
                "title": r.get("title"),
                "doi": r.get("doi"),
                "original_text": r.get("original_text"),
            }
            for r in matched_refs
        ]
        record["attribution_status"] = attribution_status
        record["attribution_uncertainty_reason"] = uncertainty_reason
        record["traceability"] = {
            "sentence_id": sent_id,
            "paragraph_id": record.get("paragraph_id"),
            "page_number": record.get("page_number"),
            "atomic_claim_id": record.get("atomic_claim_id"),
            "citation_markers": attributed_markers,
            "reference_ids": ref_ids,
        }
        enriched.append(record)

    return enriched
