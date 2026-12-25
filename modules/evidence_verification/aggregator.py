"""Citation-level aggregation and manuscript summary counts (real values only)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modules.claim_decomposition.classifier import ClaimClass
from modules.mismatch_detection.taxonomy import (
    AtomicVerdict,
    CitationVerdict,
    ProcessingStatus,
)


def aggregate_citation_verdicts(verified_claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate atomic claim verdicts per citation marker & reference IDs.

    Never mixes processing failures (SOURCE_UNAVAILABLE, etc.) with scientific verdicts.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in verified_claims:
        if item.get("claim_class") != ClaimClass.CITED_FACTUAL.value:
            continue
        markers = item.get("attributed_citation_markers") or []
        if not markers:
            continue
        for marker in markers:
            grouped[str(marker)].append(item)

    results: list[dict[str, Any]] = []
    for marker, claims in sorted(grouped.items()):
        verdicts: list[str] = []
        unavailable_count = 0
        conflict_count = 0
        ref_ids: list[str] = []
        mismatches: list[str] = []
        claim_ids: list[str] = []

        for c in claims:
            claim_ids.append(str(c.get("atomic_claim_id")))
            for rid in c.get("attributed_reference_ids") or []:
                if rid not in ref_ids:
                    ref_ids.append(str(rid))
            p1 = c.get("verification_pass_1") or {}
            dual = c.get("dual_verification") or {}
            if dual.get("agreement_status") == "DISAGREE":
                conflict_count += 1
            if p1.get("processing_status") != ProcessingStatus.COMPLETED.value:
                unavailable_count += 1
                continue
            final_v = c.get("final_verdict") or p1.get("verdict")
            if final_v:
                verdicts.append(str(final_v))
            for mm in p1.get("mismatch_categories") or []:
                if mm not in mismatches:
                    mismatches.append(mm)

        if conflict_count > 0:
            agg_verdict = CitationVerdict.CONFLICTING_VERIFICATION.value
            proc_status = ProcessingStatus.COMPLETED.value
        elif not verdicts:
            agg_verdict = None
            proc_status = ProcessingStatus.SOURCE_UNAVAILABLE.value
        else:
            vset = set(verdicts)
            proc_status = ProcessingStatus.COMPLETED.value
            if vset == {AtomicVerdict.SUPPORTED.value}:
                agg_verdict = CitationVerdict.SUPPORTED.value
            elif vset == {AtomicVerdict.CONTRADICTED.value}:
                agg_verdict = CitationVerdict.CONTRADICTED.value
            elif vset == {AtomicVerdict.INSUFFICIENT_EVIDENCE.value}:
                agg_verdict = CitationVerdict.INSUFFICIENT_EVIDENCE.value
            else:
                agg_verdict = CitationVerdict.PARTIALLY_SUPPORTED.value

        results.append(
            {
                "citation_marker": marker,
                "reference_ids": ref_ids,
                "atomic_claim_ids": claim_ids,
                "atomic_claim_count": len(claims),
                "completed_claim_count": len(verdicts),
                "unavailable_claim_count": unavailable_count,
                "conflict_count": conflict_count,
                "citation_verdict": agg_verdict,
                "processing_status": proc_status,
                "mismatch_categories": mismatches,
            }
        )
    return results


def build_verification_summary(
    stage2_result: dict[str, Any],
    verified_claims: list[dict[str, Any]],
    citation_aggregations: list[dict[str, Any]],
    *,
    max_claims_to_verify: int | None = None,
) -> dict[str, Any]:
    """Compute exact manuscript dashboard metrics without hardcoded placeholders."""
    cited_factual = 0
    uncited_factual = 0
    non_factual = 0
    uncertain_class = 0
    evaluated_claims = 0
    deferred_claims = 0
    supported = 0
    contradicted = 0
    insufficient = 0
    conflicting = 0
    unavailable = 0
    processing_failures = 0

    for c in verified_claims:
        cls = c.get("claim_class")
        if cls == ClaimClass.CITED_FACTUAL.value:
            cited_factual += 1
        elif cls == ClaimClass.UNCITED_FACTUAL.value:
            uncited_factual += 1
        elif cls == ClaimClass.NON_FACTUAL.value:
            non_factual += 1
        elif cls == ClaimClass.CLASSIFICATION_UNCERTAIN.value:
            uncertain_class += 1

        if cls in (ClaimClass.NON_FACTUAL.value, ClaimClass.CLASSIFICATION_UNCERTAIN.value):
            continue

        p1 = c.get("verification_pass_1") or {}
        status = p1.get("processing_status")
        if c.get("deferred_by_limit") or status == ProcessingStatus.NOT_EVALUATED.value:
            deferred_claims += 1
            continue

        evaluated_claims += 1
        if status == ProcessingStatus.SOURCE_UNAVAILABLE.value:
            unavailable += 1
            continue
        if status in (ProcessingStatus.EXTRACTION_FAILED.value, ProcessingStatus.RETRIEVAL_FAILED.value):
            processing_failures += 1
            continue

        final_v = c.get("final_verdict") or p1.get("verdict")
        if final_v == "CONFLICTING_VERIFICATION":
            conflicting += 1
        elif final_v == AtomicVerdict.SUPPORTED.value:
            supported += 1
        elif final_v == AtomicVerdict.CONTRADICTED.value:
            contradicted += 1
        elif final_v == AtomicVerdict.INSUFFICIENT_EVIDENCE.value:
            insufficient += 1

    partially_supported_citations = sum(
        1 for a in citation_aggregations if a.get("citation_verdict") == CitationVerdict.PARTIALLY_SUPPORTED.value
    )
    conflicting_citations = sum(
        1 for a in citation_aggregations if a.get("citation_verdict") == CitationVerdict.CONFLICTING_VERIFICATION.value
    )

    return {
        "total_extracted_sentences": len(stage2_result.get("sentences", [])),
        "total_atomic_claims": len(verified_claims),
        "eligible_factual_claims": cited_factual + uncited_factual,
        "max_claims_to_verify": max_claims_to_verify,
        "evaluated_claims": evaluated_claims,
        "deferred_claims": deferred_claims,
        "cited_factual_claims": cited_factual,
        "uncited_factual_claims": uncited_factual,
        "excluded_non_factual_statements": non_factual,
        "classification_uncertain_statements": uncertain_class,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "insufficient_evidence_claims": insufficient,
        "conflicting_verification_claims": conflicting,
        "partially_supported_citations": partially_supported_citations,
        "conflicting_citations": conflicting_citations,
        "unavailable_sources": unavailable,
        "processing_failures": processing_failures,
    }
