"""Contribution 3: Selective dual verification for disputed cited factual claims.

- Never overwrites the first verification pass.
- Never hides disagreements.
- Honestly reports whether the second pass used a different model/source
  or was a separate verification pass with the same model.
"""

from __future__ import annotations

from typing import Any

from modules.evidence_retrieval.chunker import chunk_text
from modules.evidence_retrieval.retriever import retrieve_evidence_for_claim
from modules.evidence_verification.nli_adapter import NLIAdapter
from modules.evidence_verification.verifier import verify_atomic_claim
from modules.mismatch_detection.taxonomy import AtomicVerdict, ProcessingStatus


def needs_dual_verification(first_result: dict[str, Any], *, confidence_threshold: float = 0.7) -> bool:
    """Selectively trigger pass 2 only for disputed or uncertain cited claims."""
    if first_result.get("processing_status") != ProcessingStatus.COMPLETED.value:
        return False
    verdict = first_result.get("verdict")
    conf = float(first_result.get("confidence", 0.0) or 0.0)
    if verdict in (
        AtomicVerdict.CONTRADICTED.value,
        AtomicVerdict.INSUFFICIENT_EVIDENCE.value,
    ):
        return True
    if first_result.get("mismatch_categories"):
        return True
    return conf < confidence_threshold


def run_dual_verification(
    claim: dict[str, Any],
    first_result: dict[str, Any],
    *,
    secondary_passages: list[dict[str, Any]] | None = None,
    all_source_chunks: list[dict[str, Any]] | None = None,
    nli_adapter: NLIAdapter | None = None,
    llm: Any | None = None,
    use_attribute_alignment: bool = True,
) -> dict[str, Any]:
    """Execute independent/separate second verification pass and compare both results."""
    claim_text = str(claim.get("atomic_claim_text", ""))
    first_chunk_id = first_result.get("evidence_chunk_id")

    # Prefer genuinely independent secondary passages; otherwise re-retrieve with
    # an alternate retrieval strategy (tfidf_only) excluding the pass-1 top chunk.
    pass2_passages: list[dict[str, Any]] = []
    evidence_independence = "alternate_retrieval_same_source"
    if secondary_passages:
        pass2_passages = list(secondary_passages)
        evidence_independence = "independent_external_source"
    elif all_source_chunks:
        alt_hits = retrieve_evidence_for_claim(
            claim_text,
            all_source_chunks,
            top_k=5,
            strategy="tfidf_only",
        )
        non_overlapping = [h for h in alt_hits if h.get("chunk_id") != first_chunk_id]
        if non_overlapping:
            pass2_passages = non_overlapping[:3]
            evidence_independence = "alternate_passage_same_source"
        elif alt_hits:
            pass2_passages = alt_hits[:3]

    if not pass2_passages:
        return {
            "triggered": True,
            "second_result": None,
            "agreement_status": "SECOND_SOURCE_UNAVAILABLE",
            "evidence_independence": "none",
            "model_independence": "none",
            "final_verdict": first_result.get("verdict"),
            "note": "Disputed claim triggered dual verification, but no additional evidence passage was available.",
        }

    # Run second pass (prefer secondary provider/model if configured).
    has_secondary_model = bool(llm is not None and getattr(llm, "has_independent_secondary", lambda: False)())
    second_result = verify_atomic_claim(
        claim,
        pass2_passages,
        nli_adapter=nli_adapter,
        llm=llm,
        use_attribute_alignment=use_attribute_alignment,
        prefer_secondary_llm=has_secondary_model,
        cache_role="verify_pass2",
    )

    p1_model = (first_result.get("provider"), first_result.get("model"))
    p2_model = (second_result.get("provider"), second_result.get("model"))
    if llm is None:
        model_independence = "deterministic_local_pass"
    elif p1_model != p2_model and all(p2_model):
        model_independence = "independent_model"
    else:
        model_independence = "separate_pass_same_model"

    v1 = first_result.get("verdict")
    v2 = second_result.get("verdict")
    if v1 == v2:
        agreement = "AGREE"
        final_verdict = v1
        note = "Both verification passes agree."
    elif (
        {v1, v2} == {AtomicVerdict.SUPPORTED.value, AtomicVerdict.CONTRADICTED.value}
    ):
        agreement = "DISAGREE"
        final_verdict = "CONFLICTING_VERIFICATION"
        note = f"Conflict retained transparently: pass 1 returned {v1}, pass 2 returned {v2}."
    else:
        agreement = "PARTIAL_AGREEMENT"
        # Preserve caution when one pass finds insufficient evidence and the other commits.
        final_verdict = v1 if v1 == AtomicVerdict.CONTRADICTED.value else v2
        if v1 == AtomicVerdict.INSUFFICIENT_EVIDENCE.value or v2 == AtomicVerdict.INSUFFICIENT_EVIDENCE.value:
            note = f"Passes differ in certainty: pass 1 returned {v1}, pass 2 returned {v2}."
        else:
            note = f"Pass 1 ({v1}) vs Pass 2 ({v2})."

    return {
        "triggered": True,
        "second_result": second_result,
        "agreement_status": agreement,
        "evidence_independence": evidence_independence,
        "model_independence": model_independence,
        "final_verdict": final_verdict,
        "note": note,
    }


def make_secondary_passages_from_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert multi-source scholarly search hits into ranked chunk dicts for pass 2."""
    passages: list[dict[str, Any]] = []
    for hit in hits:
        text = hit.get("full_text") or hit.get("abstract") or ""
        if not text:
            continue
        chunks = chunk_text(
            text,
            paper_id=str(hit.get("paper_id") or hit.get("source") or "external"),
            page_number=None,
            doi=hit.get("doi"),
            source_url=hit.get("url"),
            source_title=hit.get("title"),
            availability_level=hit.get("availability_level", "ABSTRACT_ONLY"),
        )
        passages.extend(chunks[:2])
    return passages
