"""Evidence-grounded sentence-level correction reconstructing verified original sentences.

Design principles:
- Reuses existing atomic claims, traceability metadata, verdicts, evidence quotes,
  and deterministic corrections from attribute_aligner.py / verifier.py.
- Preserves original sentences untouched (never modifies uploaded documents).
- Deterministic logic runs first; an optional LLM may refine phrasing ONLY if
  its output passes strict numeric, causal, and citation grounding validation.
- Never invents facts, numbers, populations, outcomes, or experimental conditions.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from enum import Enum
from typing import Any

from modules.claim_decomposition.classifier import ClaimClass
from modules.mismatch_detection.taxonomy import AtomicVerdict, MismatchCategory, ProcessingStatus


class CorrectionStatus(str, Enum):
    CORRECTED = "CORRECTED"
    PARTIALLY_CORRECTED = "PARTIALLY_CORRECTED"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
    NO_CORRECTION_AVAILABLE = "NO_CORRECTION_AVAILABLE"


_TRAILING_MARKER_RE = re.compile(
    r"\s*(?:\[\d+(?:\s*[-–,]\s*\d+)*\]|\([A-Z][A-Za-z'’-]+(?:\s+et\s+al\.)?,?\s*(?:19|20)\d{2}[a-z]?\))\s*$"
)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?")
_NOT_EVAL_RE = re.compile(
    r"\b(?:not\s+evaluated|not\s+tested|not\s+measured|not\s+assessed|not\s+reported|not\s+examined|no\s+data\s+on)\b",
    re.IGNORECASE,
)
_STRONG_CAUSAL_RE = re.compile(r"\b(?:directly\s+)?(?:causes?|caused|proves?|proven)\b", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")

_LLM_CORRECT_PROMPT = """You rewrite a single scientific manuscript sentence using ONLY the verified atomic claim results and supporting evidence provided.
Return ONLY valid JSON:
{"corrected_sentence": "rewritten sentence using only supported/evidence-backed facts", "explanation": "brief note of changes"}
Strict rules:
- Preserve SUPPORTED claims unchanged.
- Apply evidence-grounded replacements for CONTRADICTED claims.
- Do NOT introduce ANY new numbers, percentages, populations, outcomes, citations, or facts absent from the evidence or original sentence.
- Do NOT state INSUFFICIENT_EVIDENCE claims as verified facts or as proven false.
- Preserve valid citation markers."""


def _strip_trailing_period_and_marker(text: str) -> str:
    s = (text or "").strip()
    if s.endswith("."):
        s = s[:-1].strip()
    s = _TRAILING_MARKER_RE.sub("", s).strip()
    return s.rstrip(". ;,")


def _extract_numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in _NUMBER_TOKEN_RE.finditer(text or "")}


def _ensure_sentence_period(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    if s[-1] not in ".!?":
        return s + "."
    return s


def _validate_llm_correction(
    candidate: str,
    original_sentence: str,
    atomic_claims: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Reject LLM corrections that introduce unsupported numbers, causal overstatements, or invented citations."""
    text = (candidate or "").strip()
    if not text:
        return False, "LLM returned an empty correction."

    allowed_text_parts = [original_sentence]
    allowed_cites = set(_BRACKET_CITE_RE.findall(original_sentence))
    has_causal_overstatement = False

    for c in atomic_claims:
        p1 = c.get("verification_pass_1") or {}
        for field in (
            p1.get("evidence_quote"),
            p1.get("evidence_passage"),
            p1.get("correction_suggestion"),
        ):
            if field:
                allowed_text_parts.append(str(field))
        for marker in c.get("attributed_citation_markers") or []:
            allowed_cites.update(_BRACKET_CITE_RE.findall(str(marker)))
        if MismatchCategory.CAUSAL_OVERSTATEMENT.value in (p1.get("mismatch_categories") or []):
            has_causal_overstatement = True

    allowed_numbers = _extract_numbers(" ".join(allowed_text_parts))
    candidate_numbers = _extract_numbers(text)
    invented_numbers = candidate_numbers - allowed_numbers
    if invented_numbers:
        return (
            False,
            f"LLM introduced unsupported numerical value(s): {', '.join(sorted(invented_numbers))}.",
        )

    candidate_cites = set(_BRACKET_CITE_RE.findall(text))
    invented_cites = candidate_cites - allowed_cites
    if invented_cites:
        return (
            False,
            f"LLM introduced unsupported citation marker(s): {', '.join(sorted(invented_cites))}.",
        )

    if has_causal_overstatement and _STRONG_CAUSAL_RE.search(text):
        return (
            False,
            "LLM retained or reintroduced strong causal language after a CAUSAL_OVERSTATEMENT mismatch.",
        )

    return True, None


def _reconstruct_sentence_deterministic(
    original_sentence: str,
    factual_claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically build a corrected sentence from verified atomic claims."""
    segments: list[str] = []
    notes: list[str] = []
    all_citations: list[str] = []
    all_mismatches: list[str] = []
    removed_or_unverified: list[str] = []

    supported_count = 0
    corrected_count = 0
    insufficient_count = 0
    unavailable_count = 0
    conflict_count = 0
    needs_human_review = False
    has_ambiguous_attribution = False

    for claim in factual_claims:
        p1 = claim.get("verification_pass_1") or {}
        proc_status = p1.get("processing_status")
        verdict = claim.get("final_verdict") or p1.get("verdict")
        claim_text = str(claim.get("atomic_claim_text") or "").strip()
        attr_status = claim.get("attribution_status")
        mismatches = list(p1.get("mismatch_categories") or [])
        for mm in mismatches:
            if mm not in all_mismatches:
                all_mismatches.append(mm)
        for marker in claim.get("attributed_citation_markers") or []:
            if marker not in all_citations:
                all_citations.append(str(marker))

        if attr_status == "AMBIGUOUS":
            has_ambiguous_attribution = True

        # 1. Conflicting verification -> never pick one silently
        if verdict == "CONFLICTING_VERIFICATION":
            conflict_count += 1
            needs_human_review = True
            notes.append(
                f"{claim.get('atomic_claim_id')}: Conflicting verification results require human review."
            )
            continue

        # 2. Source unavailable / failed processing -> never invent replacement
        if proc_status in (
            ProcessingStatus.SOURCE_UNAVAILABLE.value,
            ProcessingStatus.EXTRACTION_FAILED.value,
            ProcessingStatus.RETRIEVAL_FAILED.value,
        ):
            unavailable_count += 1
            notes.append(
                f"{claim.get('atomic_claim_id')}: Source could not be verified ({proc_status})."
            )
            continue

        if proc_status == ProcessingStatus.CLASSIFICATION_UNCERTAIN.value:
            needs_human_review = True
            notes.append(
                f"{claim.get('atomic_claim_id')}: Classification uncertain; requires human review."
            )
            continue

        # 3. SUPPORTED -> preserve verbatim without unnecessary rewriting
        if verdict == AtomicVerdict.SUPPORTED.value:
            supported_count += 1
            segments.append(_ensure_sentence_period(_strip_trailing_period_and_marker(claim_text)))
            continue

        # 4. CONTRADICTED -> apply deterministic evidence-grounded correction ONLY if
        # attribution is unambiguous and evidence relevance is not LOW.
        if verdict == AtomicVerdict.CONTRADICTED.value:
            suggestion = (p1.get("correction_suggestion") or "").strip()
            if attr_status == "AMBIGUOUS":
                needs_human_review = True
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Contradicted claim has ambiguous citation attribution; review before editing."
                )
                continue
            if p1.get("evidence_relevance") == "LOW":
                needs_human_review = True
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Retrieved evidence has low topical relevance; automatic correction withheld for human review."
                )
                continue
            incompatible_ctx = {
                MismatchCategory.OUTCOME_MISMATCH.value,
                MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
                MismatchCategory.POPULATION_MISMATCH.value,
                MismatchCategory.TEMPORAL_MISMATCH.value,
                MismatchCategory.INTERVENTION_MISMATCH.value,
            }
            if incompatible_ctx.intersection(mismatches):
                needs_human_review = True
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Incompatible measurement context ({', '.join(sorted(incompatible_ctx.intersection(mismatches)))}); automatic correction withheld for human review."
                )
                continue
            if suggestion and suggestion != claim_text:
                corrected_count += 1
                segments.append(_ensure_sentence_period(_strip_trailing_period_and_marker(suggestion)))
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Replaced contradicted wording using verified evidence ({', '.join(mismatches) or 'mismatch'})."
                )
            else:
                needs_human_review = True
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Contradicted ({', '.join(mismatches) or 'mismatch'}), but no safe deterministic replacement is available."
                )
            continue

        # 5. INSUFFICIENT_EVIDENCE -> never state as verified or proven false
        if verdict == AtomicVerdict.INSUFFICIENT_EVIDENCE.value:
            insufficient_count += 1
            quote = str(p1.get("evidence_quote") or "").strip()
            if quote and _NOT_EVAL_RE.search(quote):
                # Preserve exact evidence statement noting the aspect was not evaluated (e.g., Example B).
                segments.append(_ensure_sentence_period(_strip_trailing_period_and_marker(quote)))
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Rewritten conservatively using evidence statement that this scope was not evaluated."
                )
            else:
                removed_or_unverified.append(claim_text)
                notes.append(
                    f"{claim.get('atomic_claim_id')}: Removed unverified assertion; available evidence does not establish it."
                )
            continue

    # Decide overall correction status using the 4 required values.
    total_factual = len(factual_claims)
    if conflict_count > 0 or needs_human_review:
        status = CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
        reconstructed = None
    elif total_factual == 0 or unavailable_count == total_factual:
        status = CorrectionStatus.NO_CORRECTION_AVAILABLE.value
        reconstructed = None
    elif supported_count == total_factual and corrected_count == 0 and insufficient_count == 0:
        # All claims supported — preserve original sentence unchanged.
        status = CorrectionStatus.NO_CORRECTION_AVAILABLE.value
        reconstructed = original_sentence
        notes.append("All factual atomic claims are supported by evidence; original sentence preserved unchanged.")
    elif segments and (corrected_count > 0 or insufficient_count > 0) and unavailable_count == 0 and not has_ambiguous_attribution:
        # Cleanly join reconstructed segments and preserve citation markers once.
        joined = " ".join(s for s in segments if s).strip()
        if all_citations and not any(m in joined for m in all_citations):
            joined = joined[:-1] + " " + " ".join(all_citations) + "." if joined.endswith(".") else joined + " " + " ".join(all_citations)
        reconstructed = joined
        status = (
            CorrectionStatus.CORRECTED.value
            if insufficient_count == 0
            else CorrectionStatus.PARTIALLY_CORRECTED.value
        )
    elif segments:
        joined = " ".join(s for s in segments if s).strip()
        if all_citations and not any(m in joined for m in all_citations):
            joined = joined[:-1] + " " + " ".join(all_citations) + "." if joined.endswith(".") else joined + " " + " ".join(all_citations)
        reconstructed = joined
        status = CorrectionStatus.PARTIALLY_CORRECTED.value
    else:
        status = CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
        reconstructed = None
        if insufficient_count > 0 and not notes:
            notes.append("No claim in this sentence could be established by available evidence.")

    return {
        "suggested_corrected_sentence": reconstructed,
        "correction_status": status,
        "citation_markers": all_citations,
        "mismatch_categories": all_mismatches,
        "removed_or_unverified_claims": removed_or_unverified,
        "notes": notes,
        "has_changes": bool(reconstructed is not None and reconstructed.strip() != original_sentence.strip()),
    }


def build_sentence_corrections(
    verified_claims: list[dict[str, Any]],
    *,
    llm: Any | None = None,
    use_llm_refinement: bool = False,
) -> list[dict[str, Any]]:
    """Group verified atomic claims by original_sentence_id and reconstruct corrections.

    Does not mutate verified_claims or original sentences.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for claim in verified_claims:
        sid = str(claim.get("original_sentence_id") or "")
        if not sid:
            continue
        if sid not in grouped:
            order.append(sid)
        grouped[sid].append(claim)

    results: list[dict[str, Any]] = []
    for sid in order:
        claims = grouped[sid]
        original_sentence = str(claims[0].get("original_sentence") or "")
        page_number = claims[0].get("page_number")
        paragraph_id = claims[0].get("paragraph_id")

        factual = [
            c
            for c in claims
            if c.get("claim_class") in (ClaimClass.CITED_FACTUAL.value, ClaimClass.UNCITED_FACTUAL.value)
        ]
        # Skip sentences containing only excluded non-factual content.
        if not factual:
            continue

        det = _reconstruct_sentence_deterministic(original_sentence, factual)
        suggested = det["suggested_corrected_sentence"]
        status = det["correction_status"]
        method = "deterministic"
        llm_rejected = False
        llm_rejection_reason: str | None = None

        # Optional LLM phrasing refinement — strictly validated against evidence.
        if (
            llm is not None
            and use_llm_refinement
            and status in (CorrectionStatus.CORRECTED.value, CorrectionStatus.PARTIALLY_CORRECTED.value)
            and suggested is not None
        ):
            payload = {
                "original_sentence": original_sentence,
                "deterministic_candidate": suggested,
                "atomic_claims": [
                    {
                        "atomic_claim_id": c.get("atomic_claim_id"),
                        "atomic_claim_text": c.get("atomic_claim_text"),
                        "verdict": c.get("final_verdict") or (c.get("verification_pass_1") or {}).get("verdict"),
                        "mismatch_categories": (c.get("verification_pass_1") or {}).get("mismatch_categories") or [],
                        "correction_suggestion": (c.get("verification_pass_1") or {}).get("correction_suggestion"),
                        "evidence_quote": (c.get("verification_pass_1") or {}).get("evidence_quote"),
                        "citation_markers": c.get("attributed_citation_markers") or [],
                    }
                    for c in factual
                ],
            }
            try:
                if hasattr(llm, "generate_json_with_meta"):
                    resp, _meta = llm.generate_json_with_meta(
                        _LLM_CORRECT_PROMPT,
                        json.dumps(payload, ensure_ascii=False),
                        cache_role="sentence_correction",
                    )
                else:
                    resp = llm.generate_json(
                        _LLM_CORRECT_PROMPT,
                        json.dumps(payload, ensure_ascii=False),
                    )
                candidate = str((resp or {}).get("corrected_sentence") or "").strip()
                ok, reason = _validate_llm_correction(candidate, original_sentence, factual)
                if ok:
                    suggested = candidate
                    method = "deterministic+llm_validated"
                else:
                    llm_rejected = True
                    llm_rejection_reason = reason
                    det["notes"].append(f"LLM refinement rejected: {reason} Kept deterministic correction.")
            except Exception as error:
                llm_rejected = True
                llm_rejection_reason = str(error)[:200]
                det["notes"].append("LLM refinement unavailable; kept deterministic correction.")

        # Collect evidence summary for traceability.
        claim_summaries = []
        evidence_sources = []
        for c in factual:
            p1 = c.get("verification_pass_1") or {}
            claim_summaries.append(
                {
                    "atomic_claim_id": c.get("atomic_claim_id"),
                    "atomic_claim_text": c.get("atomic_claim_text"),
                    "verdict": c.get("final_verdict") or p1.get("verdict"),
                    "processing_status": p1.get("processing_status"),
                    "mismatch_categories": list(p1.get("mismatch_categories") or []),
                    "correction_suggestion": p1.get("correction_suggestion"),
                    "attribution_status": c.get("attribution_status"),
                    "citation_markers": list(c.get("attributed_citation_markers") or []),
                    "reference_ids": list(c.get("attributed_reference_ids") or []),
                    "evidence_quote": p1.get("evidence_quote") or "",
                    "evidence_source_title": p1.get("evidence_source_title"),
                    "evidence_page": p1.get("evidence_page"),
                    "evidence_doi": p1.get("evidence_doi"),
                }
            )
            if p1.get("evidence_source_title") or p1.get("evidence_quote"):
                evidence_sources.append(
                    {
                        "atomic_claim_id": c.get("atomic_claim_id"),
                        "source_title": p1.get("evidence_source_title"),
                        "doi": p1.get("evidence_doi"),
                        "page": p1.get("evidence_page"),
                        "quote": p1.get("evidence_quote"),
                    }
                )

        results.append(
            {
                "original_sentence_id": sid,
                "original_sentence": original_sentence,
                "page_number": page_number,
                "paragraph_id": paragraph_id,
                "suggested_corrected_sentence": suggested,
                "correction_status": status,
                "has_changes": bool(suggested is not None and suggested.strip() != original_sentence.strip()),
                "correction_method": method,
                "llm_validation_rejected": llm_rejected,
                "llm_rejection_reason": llm_rejection_reason,
                "citation_markers": det["citation_markers"],
                "mismatch_categories": det["mismatch_categories"],
                "removed_or_unverified_claims": det["removed_or_unverified_claims"],
                "atomic_claims": claim_summaries,
                "evidence_sources": evidence_sources,
                "notes": det["notes"],
                "disclaimer": "Suggested correction derived from retrieved evidence; requires author review before editing the manuscript.",
            }
        )

    return results
