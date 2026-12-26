"""Evidence-grounded atomic claim verification combining retrieval, NLI, attributes, and optional LLM."""

from __future__ import annotations

import json
import re
from typing import Any

from modules.evidence_verification.nli_adapter import NLIAdapter
from modules.mismatch_detection.attribute_aligner import align_scientific_attributes
from modules.mismatch_detection.taxonomy import (
    AtomicVerdict,
    MismatchCategory,
    ProcessingStatus,
)


_VERIFY_SYSTEM_PROMPT = """You are CiteGuard, an evidence-auditing scientific claim verifier.
Evaluate whether the PROVIDED EVIDENCE supports, contradicts, or provides insufficient evidence for the ATOMIC CLAIM.
Return ONLY valid JSON:
{
  "verdict": "SUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE",
  "confidence": 0.0,
  "evidence_quote": "verbatim quote copied from the provided evidence, or empty string",
  "mismatch_categories": ["NUMERICAL_MISMATCH|POPULATION_MISMATCH|SAMPLE_SIZE_MISMATCH|INTERVENTION_MISMATCH|OUTCOME_MISMATCH|CAUSAL_OVERSTATEMENT|SCOPE_MISMATCH|TEMPORAL_MISMATCH|EXPERIMENTAL_CONDITION_MISMATCH|DIRECTIONAL_MISMATCH|MISSING_CONTEXT|OTHER"],
  "explanation": "concise evidence-grounded explanation",
  "correction_suggestion": "grounded correction using only evidence values, or empty string"
}
Strict rules:
- Absence of evidence or 'not evaluated' MUST be INSUFFICIENT_EVIDENCE, NOT CONTRADICTED.
- Never fabricate quotes, numbers, or citations.
- Distinguish wording paraphrases from real scientific mismatches."""


def verify_quote_in_source(quote: str, source_text: str) -> tuple[bool, int, int]:
    """Check whether an extracted quote actually appears in source_text (exact or normalized whitespace)."""
    q = (quote or "").strip()
    src = source_text or ""
    if not q or not src:
        return False, -1, -1
    pos = src.find(q[:60])
    if pos >= 0:
        return True, pos, pos + len(q)
    norm_src = re.sub(r"\s+", " ", src).strip()
    norm_q = re.sub(r"\s+", " ", q).strip()
    if norm_q and norm_q[:60].lower() in norm_src.lower():
        approx = norm_src.lower().find(norm_q[:60].lower())
        return True, approx, approx + len(norm_q)
    return False, -1, -1


def _clamp_conf(value: Any, default: float = 0.5) -> float:
    try:
        v = float(value)
        if v != v:  # NaN
            return default
        return round(max(0.0, min(1.0, v)), 4)
    except (TypeError, ValueError):
        return default


_GENERIC_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "been", "being", "not", "but", "can", "could", "will",
    "would", "may", "might", "should", "also", "more", "most", "less", "than",
    "then", "when", "where", "which", "while", "what", "who", "into", "over",
    "under", "between", "among", "after", "before", "during", "through", "about",
    "their", "there", "these", "those", "such", "only", "both", "each", "other",
    "some", "many", "very", "used", "using", "based", "found", "show", "showed",
    "shows", "shown", "reported", "reports", "report", "results", "result",
    "study", "studies", "paper", "estimated", "estimate", "confidence", "full",
    "total", "level", "rate", "rates", "value", "values", "high", "higher",
    "low", "lower", "significant", "significantly", "across", "within", "without",
}


def _topic_tokens(text: str) -> set[str]:
    """Extract normalized topical content tokens excluding generic filler words."""
    tokens: set[str] = set()
    for raw in re.findall(r"[a-z]{3,}", (text or "").lower()):
        if raw in _GENERIC_STOPWORDS:
            continue
        tok = raw
        if len(tok) > 5 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 5 and tok.endswith("ing"):
            tok = tok[:-3]
        elif len(tok) > 4 and tok.endswith("ed"):
            tok = tok[:-2]
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        if tok not in _GENERIC_STOPWORDS and len(tok) >= 3:
            tokens.add(tok)
    return tokens


def assess_topical_relevance(
    claim_text: str,
    evidence_text: str,
    source_title: str = "",
    original_sentence: str = "",
) -> dict[str, Any]:
    """Evaluate topical overlap so unrelated papers cannot trigger numeric swaps.

    Uses `original_sentence` (when provided) to preserve domain nouns lost during
    atomic claim decomposition. Never awards HIGH relevance on only 1-2 shared
    tokens when the claim context has 4+ topical terms.
    """
    full_claim_context = f"{original_sentence} {claim_text}".strip() if original_sentence else claim_text
    c_toks = _topic_tokens(full_claim_context)
    e_toks = _topic_tokens(f"{source_title} {evidence_text}")
    if not c_toks:
        return {"level": "LOW", "score": 0.0, "shared_terms": []}
    shared = sorted(c_toks & e_toks)
    coverage = len(shared) / len(c_toks)

    if len(c_toks) >= 4 and len(shared) <= 2:
        # Prevent 2 generic overlapping tokens (e.g. 'corpus', 'reproduce') from
        # certifying an unrelated paper as HIGH/MODERATE relevance.
        level = "LOW"
    elif (len(shared) >= 3 and coverage >= 0.4) or (len(shared) >= 4 and coverage >= 0.3):
        level = "HIGH"
    elif len(shared) >= 2 and coverage >= 0.55 and len(c_toks) <= 3:
        level = "MODERATE"
    elif len(shared) >= 3 and coverage >= 0.2:
        level = "MODERATE"
    else:
        level = "LOW"
    return {
        "level": level,
        "score": round(coverage, 3),
        "shared_terms": shared[:8],
    }


def _best_evidence_sentence(claim_text: str, evidence_text: str) -> str:
    """Select the single most relevant sentence from a passage as a verbatim quote."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (evidence_text or "").strip()) if s.strip()]
    if not sentences:
        return (evidence_text or "")[:300]
    c_words = set(re.findall(r"[a-z0-9%]+", claim_text.lower()))
    best = max(
        sentences,
        key=lambda s: len(c_words & set(re.findall(r"[a-z0-9%]+", s.lower()))),
    )
    return best


def verify_atomic_claim(
    claim: dict[str, Any],
    evidence_passages: list[dict[str, Any]],
    *,
    nli_adapter: NLIAdapter | None = None,
    llm: Any | None = None,
    use_attribute_alignment: bool = True,
    prefer_secondary_llm: bool = False,
    cache_role: str = "verify_pass1",
    unavailable_status: str = ProcessingStatus.SOURCE_UNAVAILABLE.value,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Verify one atomic claim against ranked evidence passages.

    Never converts a missing/unavailable source into CONTRADICTED.
    """
    if not evidence_passages:
        return {
            "verdict": None,
            "processing_status": unavailable_status,
            "confidence": 0.0,
            "evidence_quote": "",
            "quote_verified_in_source": False,
            "evidence_passage": None,
            "evidence_page": None,
            "evidence_source_title": None,
            "evidence_doi": None,
            "evidence_url": None,
            "availability_level": "UNAVAILABLE",
            "mismatch_categories": [],
            "attribute_comparisons": [],
            "alignment_score": 0.0,
            "nli_result": None,
            "explanation": unavailable_reason or "No accessible evidence passages found.",
            "correction_suggestion": None,
            "verification_method": "none",
            "provider": None,
            "model": None,
        }

    claim_text = str(claim.get("atomic_claim_text", ""))
    orig_sentence = str(claim.get("original_sentence") or "")
    top = evidence_passages[0]
    combined_text = "\n\n".join(p.get("text", "") for p in evidence_passages[:3] if p.get("text"))
    evidence_text = top.get("text", "")
    relevance = assess_topical_relevance(
        claim_text,
        combined_text,
        source_title=str(top.get("source_title") or ""),
        original_sentence=orig_sentence,
    )

    # 1. Scientific attribute alignment (Contribution 1)
    if use_attribute_alignment:
        alignment = align_scientific_attributes(claim_text, evidence_text)
        if (
            not alignment["attribute_comparisons"]
            and len(evidence_passages) > 1
        ):
            alt_alignment = align_scientific_attributes(claim_text, combined_text)
            if alt_alignment["attribute_comparisons"]:
                alignment = alt_alignment
                evidence_text = combined_text
    else:
        alignment = {
            "attribute_comparisons": [],
            "mismatch_categories": [],
            "suggested_verdict": AtomicVerdict.INSUFFICIENT_EVIDENCE.value,
            "alignment_score": 0.0,
            "correction_suggestion": None,
        }

    # 2. NLI signal (transparent lexical heuristic or optional neural NLI)
    adapter = nli_adapter or NLIAdapter()
    nli_res = adapter.predict(claim_text, evidence_text)

    # 3. Combine deterministic signals with topical relevance safety gate
    if relevance["level"] == "LOW" and cache_role == "uncited_pass1":
        # Never allow an unrelated uncited paper to contradict or numerically overwrite a claim.
        verdict = AtomicVerdict.INSUFFICIENT_EVIDENCE.value
        confidence = min(0.35, float(nli_res.get("confidence", 0.3)))
        mismatches = []
        correction = None
        explanation = (
            "Retrieved scholarly source appears only weakly related to this claim "
            f"(shared terms: {len(relevance['shared_terms'])}). "
            "Human review is required before treating it as evidence or modifying values."
        )
        alignment_comps = []
    elif use_attribute_alignment and alignment["attribute_comparisons"]:
        attr_v = alignment["suggested_verdict"]
        if attr_v == AtomicVerdict.CONTRADICTED.value:
            verdict = AtomicVerdict.CONTRADICTED.value
            confidence = max(0.75, nli_res.get("confidence", 0.7))
        elif attr_v == AtomicVerdict.SUPPORTED.value and nli_res["verdict"] != AtomicVerdict.CONTRADICTED.value:
            verdict = AtomicVerdict.SUPPORTED.value
            confidence = max(0.72, nli_res.get("confidence", 0.7))
        else:
            verdict = attr_v
            confidence = max(0.55, nli_res.get("confidence", 0.5))
        mismatches = list(alignment["mismatch_categories"])
        # Gate automatic numerical replacements when topical relevance is LOW.
        correction = (
            None
            if relevance["level"] == "LOW" and "NUMERICAL_MISMATCH" in mismatches
            else alignment.get("correction_suggestion")
        )
        alignment_comps = alignment["attribute_comparisons"]
        explanation = ""
    else:
        verdict = nli_res["verdict"]
        confidence = nli_res["confidence"]
        mismatches = list(alignment["mismatch_categories"])
        correction = None if relevance["level"] == "LOW" else alignment.get("correction_suggestion")
        alignment_comps = alignment["attribute_comparisons"]
        explanation = ""

    quote_source_text = combined_text if len(evidence_passages) > 1 else evidence_text
    quote = _best_evidence_sentence(claim_text, quote_source_text)
    quote_ok, _, _ = verify_quote_in_source(quote, quote_source_text)
    if not explanation:
        explanation_parts = [nli_res["explanation"]]
        for comp in alignment_comps:
            if comp["status"] in ("MISMATCH", "INSUFFICIENT"):
                explanation_parts.append(comp["note"])
        if relevance["level"] == "LOW" and "NUMERICAL_MISMATCH" in mismatches:
            explanation_parts.append(
                "Automatic numerical replacement withheld because topical overlap with the source is low."
            )
        explanation = " ".join(explanation_parts)
    method = f"{adapter.backend}+attribute_alignment" if use_attribute_alignment else adapter.backend
    used_provider = None
    used_model = None

    # 4. Optional LLM contextual judge (routed through ProviderManager)
    if llm is not None:
        try:
            prompt = (
                f"ATOMIC CLAIM:\n{claim_text}\n\n"
                f"PROVIDED EVIDENCE:\n{combined_text[:3500]}\n\n"
                f"PRELIMINARY ATTRIBUTE ALIGNMENT:\n"
                f"{json.dumps(alignment['attribute_comparisons'], ensure_ascii=False)}"
            )
            if hasattr(llm, "generate_json_with_meta"):
                resp, meta = llm.generate_json_with_meta(
                    _VERIFY_SYSTEM_PROMPT,
                    prompt,
                    prefer_secondary=prefer_secondary_llm,
                    cache_role=cache_role,
                )
                used_provider = meta.get("provider")
                used_model = meta.get("model")
            else:
                resp = llm.generate_json(_VERIFY_SYSTEM_PROMPT, prompt)
                used_provider = getattr(llm, "provider", None)
                used_model = getattr(llm, "model", None)

            if isinstance(resp, dict):
                valid_v = {v.value for v in AtomicVerdict}
                llm_v = str(resp.get("verdict", "")).strip().upper()
                if llm_v in valid_v:
                    verdict = llm_v
                confidence = _clamp_conf(resp.get("confidence"), default=confidence)
                llm_quote = str(resp.get("evidence_quote") or "").strip()
                if llm_quote:
                    ok, _, _ = verify_quote_in_source(llm_quote, combined_text)
                    if ok:
                        quote = llm_quote
                        quote_ok = True
                valid_mm = {m.value for m in MismatchCategory}
                for mm in resp.get("mismatch_categories") or []:
                    mm_u = str(mm).strip().upper()
                    if mm_u in valid_mm and mm_u not in mismatches:
                        mismatches.append(mm_u)
                llm_expl = str(resp.get("explanation") or "").strip()
                if llm_expl:
                    explanation = llm_expl
                llm_corr = str(resp.get("correction_suggestion") or "").strip()
                if llm_corr:
                    correction = llm_corr
                method = f"{method}+llm"
        except Exception:
            # Keep deterministic verified result safely if LLM fails/exhausts quota.
            explanation += " (LLM judge unavailable; fell back to local evidence alignment.)"

    return {
        "verdict": verdict,
        "processing_status": ProcessingStatus.COMPLETED.value,
        "confidence": _clamp_conf(confidence, default=0.5),
        "evidence_quote": quote,
        "quote_verified_in_source": quote_ok,
        "evidence_passage": evidence_text[:1200],
        "evidence_page": top.get("page_number"),
        "evidence_chunk_id": top.get("chunk_id"),
        "evidence_source_title": top.get("source_title"),
        "evidence_authors": top.get("authors"),
        "evidence_publication_date": top.get("publication_date"),
        "evidence_doi": top.get("doi"),
        "evidence_url": top.get("source_url"),
        "retrieval_score": top.get("retrieval_score"),
        "retrieval_backend": top.get("retrieval_backend"),
        "availability_level": top.get("availability_level", "FULL_TEXT"),
        "mismatch_categories": mismatches,
        "attribute_comparisons": alignment_comps,
        "alignment_score": alignment["alignment_score"],
        "evidence_relevance": relevance["level"],
        "evidence_relevance_score": relevance["score"],
        "nli_result": nli_res,
        "explanation": explanation,
        "correction_suggestion": correction,
        "verification_method": method,
        "provider": used_provider,
        "model": used_model,
    }
