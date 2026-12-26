"""End-to-end CiteGuard verification pipeline orchestrating Stages 2 through 8.

Preserves Stage 2 (schema_version: '1.2') and Stage 3A (schema_version: '3A.1')
additively and attaches 'verification' (schema_version: '2.0').
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from modules.claim_decomposition.attribution import attribute_citations_to_atomic_claims
from modules.claim_decomposition.classifier import ClaimClass, classify_atomic_claims
from modules.claim_decomposition.decomposer import ensure_atomic_claims
from modules.evidence_retrieval.chunker import chunk_pages
from modules.evidence_retrieval.cited_resolver import resolve_cited_reference
from modules.evidence_retrieval.retriever import retrieve_evidence_for_claim
from modules.evidence_retrieval.scholarly_sources import (
    SCHOLARLY_SOURCES,
    search_multi_source,
)
from modules.evidence_verification.aggregator import (
    aggregate_citation_verdicts,
    build_verification_summary,
)
from modules.evidence_verification.dual_verification import (
    make_secondary_passages_from_hits,
    needs_dual_verification,
    run_dual_verification,
)
from modules.evidence_verification.nli_adapter import NLIAdapter
from modules.evidence_verification.sentence_corrector import build_sentence_corrections
from modules.evidence_verification.verifier import verify_atomic_claim
from modules.mismatch_detection.taxonomy import ProcessingStatus


VERIFICATION_SCHEMA_VERSION = "2.0"


def _analyze_uncited_conflicts(per_source_verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    verdicts = {
        v["verdict"]
        for v in per_source_verdicts
        if v.get("verdict")
    }
    if "SUPPORTED" in verdicts and "CONTRADICTED" in verdicts:
        return {"final_verdict": "CONFLICTING_VERIFICATION", "has_conflict": True}
    if "CONTRADICTED" in verdicts:
        return {"final_verdict": "CONTRADICTED", "has_conflict": False}
    if "SUPPORTED" in verdicts:
        return {"final_verdict": "SUPPORTED", "has_conflict": False}
    return {"final_verdict": "INSUFFICIENT_EVIDENCE", "has_conflict": False}


def run_verification_pipeline(
    stage2_result: dict[str, Any],
    *,
    llm: Any | None = None,
    nli_adapter: NLIAdapter | None = None,
    local_pdf_dir: Path | None = None,
    cache_dir: Path | None = None,
    allow_online_lookup: bool = False,
    allow_direct_url: bool | None = None,
    enable_dual_verification: bool = True,
    use_attribute_alignment: bool = True,
    sentence_limit: int | None = None,
    max_claims_to_verify: int | None = None,
    previous_verification: dict[str, Any] | None = None,
    provided_evidence_map: dict[str, dict[str, Any]] | None = None,
    configuration_meta: dict[str, Any] | None = None,
    search_fn: Callable[..., list[dict[str, Any]]] = search_multi_source,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run atomic decomposition, attribution, classification, retrieval, verification, dual-check & aggregation."""
    eff_direct_url = allow_online_lookup if allow_direct_url is None else bool(allow_direct_url)
    adapter = nli_adapter or NLIAdapter()
    warnings: list[str] = []
    online_search_used = False
    direct_url_used = False
    scholarly_sources_used: set[str] = set()
    dual_selected = 0
    dual_completed = 0
    dual_agreements = 0
    dual_disagreements = 0

    # 1. Decomposition (reuses Stage 3A output if present, else deterministic offline split)
    raw_claims, decomp_source = ensure_atomic_claims(
        stage2_result,
        sentence_limit=sentence_limit,
    )

    # 2. Atomic claim–citation attribution (Contribution 2)
    attributed = attribute_citations_to_atomic_claims(raw_claims, stage2_result)

    # 3. Post-decomposition individual claim classification
    classified = classify_atomic_claims(
        attributed,
        llm=llm,
        use_llm_for_uncertain=(llm is not None),
    )

    # Resolve references lazily with an in-run cache keyed by reference_id.
    resolved_ref_cache: dict[str, dict[str, Any]] = {}
    ref_chunk_cache: dict[str, list[dict[str, Any]]] = {}
    ref_lookup = {
        str(r.get("reference_id")): r
        for r in stage2_result.get("references", [])
        if r.get("reference_id") is not None
    }

    # Build resume lookup of previously evaluated claims (never duplicate or re-verify).
    prior_evaluated: dict[str, dict[str, Any]] = {}
    if isinstance(previous_verification, dict):
        for prev_c in previous_verification.get("claims") or []:
            if not isinstance(prev_c, dict):
                continue
            prev_id = prev_c.get("atomic_claim_id")
            prev_p1 = prev_c.get("verification_pass_1") or {}
            prev_status = prev_p1.get("processing_status")
            if (
                prev_id
                and prev_c.get("claim_class") in (
                    ClaimClass.CITED_FACTUAL.value,
                    ClaimClass.UNCITED_FACTUAL.value,
                )
                and not prev_c.get("deferred_by_limit")
                and not prev_c.get("paused_by_provider")
                and prev_status not in (
                    ProcessingStatus.NOT_EVALUATED.value,
                    ProcessingStatus.RETRIEVAL_FAILED.value,
                    ProcessingStatus.EXTRACTION_FAILED.value,
                )
            ):
                prior_evaluated[str(prev_id)] = prev_c

    verified_claims: list[dict[str, Any]] = []
    seen_claim_ids: set[str] = set()
    verified_budget = max_claims_to_verify if max_claims_to_verify is not None else 10**9
    verified_so_far = 0
    total_eligible = sum(
        1
        for cl in classified
        if cl.get("claim_class") in (ClaimClass.CITED_FACTUAL.value, ClaimClass.UNCITED_FACTUAL.value)
    )
    provider_paused_reason: str | None = None

    for claim in classified:
        record = dict(claim)
        cid = str(record.get("atomic_claim_id") or "")
        if cid and cid in seen_claim_ids:
            continue
        if cid:
            seen_claim_ids.add(cid)
        claim_class = record.get("claim_class")

        # Exclude non-factual statements completely from retrieval & LLM calls!
        if claim_class == ClaimClass.NON_FACTUAL.value:
            record["verification_pass_1"] = {
                "verdict": None,
                "processing_status": ProcessingStatus.NOT_EVALUATED.value,
                "explanation": "Excluded non-factual statement (no retrieval or verification performed).",
            }
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            record["deferred_by_limit"] = False
            verified_claims.append(record)
            continue

        if claim_class == ClaimClass.CLASSIFICATION_UNCERTAIN.value:
            record["verification_pass_1"] = {
                "verdict": None,
                "processing_status": ProcessingStatus.CLASSIFICATION_UNCERTAIN.value,
                "explanation": record.get("classification_reason") or "Classification uncertain; preserved for manual review.",
            }
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            record["deferred_by_limit"] = False
            verified_claims.append(record)
            continue

        if provider_paused_reason is not None:
            record["verification_pass_1"] = {
                "verdict": None,
                "processing_status": ProcessingStatus.NOT_EVALUATED.value,
                "explanation": provider_paused_reason,
            }
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            record["deferred_by_limit"] = False
            record["paused_by_provider"] = True
            verified_claims.append(record)
            continue

        if verified_so_far >= verified_budget:
            record["verification_pass_1"] = {
                "verdict": None,
                "processing_status": ProcessingStatus.NOT_EVALUATED.value,
                "explanation": "Not evaluated because the configured maximum verification limit was reached.",
            }
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            record["deferred_by_limit"] = True
            verified_claims.append(record)
            continue

        # Reuse previously completed verification result when resuming with same/higher limit.
        if cid and cid in prior_evaluated:
            reused = dict(prior_evaluated[cid])
            reused["deferred_by_limit"] = False
            verified_claims.append(reused)
            verified_so_far += 1
            if progress_callback:
                progress_callback(verified_so_far, total_eligible, "Checking claims against research evidence")
            continue

        verified_so_far += 1
        if progress_callback:
            progress_callback(verified_so_far, total_eligible, "Checking claims against research evidence")
        claim_text = str(record.get("atomic_claim_text", ""))

        # Wrap single-claim processing so provider exhaustion pauses safely
        # without losing completed results, and unexpected errors don't abort the run.
        try:
            # Route A: Cited factual claims -> EXACT referenced paper(s)
            if claim_class == ClaimClass.CITED_FACTUAL.value:
                ref_ids = [str(r) for r in (record.get("attributed_reference_ids") or [])]
                all_chunks: list[dict[str, Any]] = []
                source_statuses: list[str] = []

                for rid in ref_ids:
                    if rid not in resolved_ref_cache:
                        ref_obj = ref_lookup.get(rid) or {"reference_id": rid, "title": "", "original_text": ""}
                        resolved = resolve_cited_reference(
                            ref_obj,
                            local_pdf_dir=local_pdf_dir,
                            allow_online=allow_online_lookup,
                            allow_direct_url=eff_direct_url,
                            cache_dir=cache_dir,
                            provided_evidence_map=provided_evidence_map,
                            search_fn=search_fn,
                        )
                        if resolved.get("source_type") in ("direct_webpage", "direct_pdf"):
                            direct_url_used = True
                        elif resolved.get("source_type") in SCHOLARLY_SOURCES:
                            online_search_used = True
                            scholarly_sources_used.add(str(resolved["source_type"]))
                        resolved_ref_cache[rid] = resolved
                        if resolved["status"] == "AVAILABLE":
                            ref_chunk_cache[rid] = chunk_pages(
                                resolved["pages"],
                                paper_id=f"ref:{rid}",
                                doi=resolved.get("doi"),
                                source_url=resolved.get("url"),
                                source_title=resolved.get("title"),
                                authors=resolved.get("authors"),
                                publication_date=resolved.get("publication_date"),
                                availability_level=resolved.get("availability_level", "FULL_TEXT"),
                            )
                        else:
                            ref_chunk_cache[rid] = []
                    res_obj = resolved_ref_cache[rid]
                    source_statuses.append(res_obj["status"])
                    all_chunks.extend(ref_chunk_cache[rid])

                if all_chunks:
                    ranked = retrieve_evidence_for_claim(claim_text, all_chunks, top_k=5)
                    if ranked:
                        p1 = verify_atomic_claim(
                            record,
                            ranked,
                            nli_adapter=adapter,
                            llm=llm,
                            use_attribute_alignment=use_attribute_alignment,
                            cache_role="cited_pass1",
                        )
                    else:
                        # Cited paper WAS retrieved, but no passage matched lexically.
                        # Do NOT mislabel an available paper as SOURCE_UNAVAILABLE.
                        p1 = {
                            "verdict": "INSUFFICIENT_EVIDENCE",
                            "processing_status": ProcessingStatus.COMPLETED.value,
                            "confidence": 0.3,
                            "evidence_quote": "",
                            "quote_verified_in_source": False,
                            "evidence_passage": None,
                            "evidence_page": None,
                            "evidence_chunk_id": None,
                            "evidence_source_title": all_chunks[0].get("source_title"),
                            "evidence_doi": all_chunks[0].get("doi"),
                            "evidence_url": all_chunks[0].get("source_url"),
                            "availability_level": all_chunks[0].get("availability_level", "FULL_TEXT"),
                            "mismatch_categories": [],
                            "attribute_comparisons": [],
                            "alignment_score": 0.0,
                            "nli_result": None,
                            "explanation": (
                                "Exact cited paper was retrieved, but no lexically relevant "
                                "passage was found for this claim."
                            ),
                            "correction_suggestion": None,
                            "verification_method": "retrieval_no_match",
                            "provider": None,
                            "model": None,
                        }
                else:
                    reason = (
                        "Attributed citation has no mapped bibliography reference ID."
                        if not ref_ids
                        else f"Exact referenced paper(s) unavailable ({', '.join(ref_ids)})."
                    )
                    p1 = verify_atomic_claim(
                        record,
                        [],
                        unavailable_status=ProcessingStatus.SOURCE_UNAVAILABLE.value,
                        unavailable_reason=reason,
                    )

                dual_out = None
                final_verdict = p1.get("verdict")
                if enable_dual_verification and needs_dual_verification(p1):
                    dual_selected += 1
                    secondary_passages = None
                    if allow_online_lookup:
                        online_search_used = True
                        alt_hits = search_fn(
                            claim_text,
                            sources=SCHOLARLY_SOURCES,
                            max_per_source=1,
                            cache_dir=cache_dir,
                        )
                        for h in alt_hits:
                            if h.get("source"):
                                scholarly_sources_used.add(str(h["source"]))
                        secondary_passages = make_secondary_passages_from_hits(alt_hits)
                    dual_out = run_dual_verification(
                        record,
                        p1,
                        secondary_passages=secondary_passages,
                        all_source_chunks=all_chunks,
                        nli_adapter=adapter,
                        llm=llm,
                        use_attribute_alignment=use_attribute_alignment,
                    )
                    if dual_out and dual_out.get("triggered"):
                        dual_completed += 1
                        if dual_out.get("agreement_status") == "AGREEMENT":
                            dual_agreements += 1
                        elif dual_out.get("agreement_status") == "DISAGREEMENT":
                            dual_disagreements += 1
                    final_verdict = dual_out.get("final_verdict")

                record["verification_pass_1"] = p1
                record["dual_verification"] = dual_out
                record["final_verdict"] = final_verdict
                record["recommended_sources"] = []
                verified_claims.append(record)
                continue

            # Route B: Uncited factual claims -> Multi-source scholarly search
            recommended_sources: list[dict[str, Any]] = []
            if allow_online_lookup:
                hits = search_fn(
                    claim_text,
                    sources=SCHOLARLY_SOURCES,
                    max_per_source=2,
                    cache_dir=cache_dir,
                )
                recommended_sources = [
                    {
                        "source": h.get("source"),
                        "title": h.get("title"),
                        "authors": h.get("authors"),
                        "year": h.get("year"),
                        "doi": h.get("doi"),
                        "url": h.get("url"),
                        "availability_level": h.get("availability_level"),
                    }
                    for h in hits
                ]
                passages = make_secondary_passages_from_hits(hits)
                if passages:
                    per_source: list[dict[str, Any]] = []
                    # Compare up to 3 top distinct sources transparently for conflicts.
                    ranked_uncited = retrieve_evidence_for_claim(claim_text, passages, top_k=5)
                    p1 = verify_atomic_claim(
                        record,
                        ranked_uncited,
                        nli_adapter=adapter,
                        llm=llm,
                        use_attribute_alignment=use_attribute_alignment,
                        cache_role="uncited_pass1",
                    )
                    seen_papers: set[str] = set()
                    for psg in ranked_uncited:
                        pid = str(psg.get("paper_id"))
                        if pid in seen_papers:
                            continue
                        seen_papers.add(pid)
                        sv = verify_atomic_claim(
                            record,
                            [psg],
                            nli_adapter=adapter,
                            llm=None,  # keep API usage lean on multi-source conflict check
                            use_attribute_alignment=use_attribute_alignment,
                        )
                        per_source.append(
                            {
                                "paper_id": pid,
                                "title": psg.get("source_title"),
                                "doi": psg.get("doi"),
                                "url": psg.get("source_url"),
                                "verdict": sv.get("verdict"),
                            }
                        )
                        if len(per_source) >= 3:
                            break
                    conflict_info = _analyze_uncited_conflicts(per_source)
                    final_v = (
                        "CONFLICTING_VERIFICATION"
                        if conflict_info["has_conflict"]
                        else p1.get("verdict")
                    )
                    record["uncited_source_comparison"] = per_source
                    record["verification_pass_1"] = p1
                    record["dual_verification"] = None
                    record["final_verdict"] = final_v
                    record["recommended_sources"] = recommended_sources
                    verified_claims.append(record)
                    continue

            # Offline uncited factual claim -> SOURCE_UNAVAILABLE (never fabricate evidence!)
            record["verification_pass_1"] = verify_atomic_claim(
                record,
                [],
                unavailable_status=ProcessingStatus.SOURCE_UNAVAILABLE.value,
                unavailable_reason=(
                    "Uncited factual claim requires scholarly search; enable online lookup to retrieve evidence."
                    if not allow_online_lookup
                    else "No readable scholarly evidence found across configured sources."
                ),
            )
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = recommended_sources
            verified_claims.append(record)
        except Exception as claim_exc:
            exc_name = type(claim_exc).__name__
            if exc_name in ("RateLimitError", "AllProvidersExhaustedError", "LLMUnavailableError"):
                provider_paused_reason = (
                    "Verification paused because the configured AI service is unavailable or "
                    "reached its quota limit. Completed results are saved; run analysis again later to resume."
                )
                warnings.append(provider_paused_reason)
                record["verification_pass_1"] = {
                    "verdict": None,
                    "processing_status": ProcessingStatus.NOT_EVALUATED.value,
                    "explanation": provider_paused_reason,
                }
                record["paused_by_provider"] = True
            else:
                record["verification_pass_1"] = {
                    "verdict": None,
                    "processing_status": ProcessingStatus.RETRIEVAL_FAILED.value,
                    "explanation": f"Could not complete verification for this claim ({exc_name}).",
                }
                warnings.append(f"Claim {cid or 'unknown'} encountered a processing error ({exc_name}).")
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            record["deferred_by_limit"] = False
            verified_claims.append(record)

    citation_aggs = aggregate_citation_verdicts(verified_claims)
    sentence_corrections = build_sentence_corrections(
        verified_claims,
        llm=llm,
        use_llm_refinement=(llm is not None),
    )
    summary = build_verification_summary(
        stage2_result,
        verified_claims,
        citation_aggs,
        max_claims_to_verify=max_claims_to_verify,
    )

    # Distinguish configured LLM metadata from actually-used inference provider.
    configured_provider = (
        getattr(getattr(llm, "config", None), "provider", getattr(llm, "provider", None))
        if llm
        else None
    )
    configured_model = (
        getattr(getattr(llm, "config", None), "model", getattr(llm, "model", None))
        if llm
        else None
    )
    if configured_provider in ("", "none", "disabled"):
        configured_provider = None
        configured_model = None

    actual_providers: list[str] = []
    actual_models: list[str] = []
    backends_used: set[str] = set()
    for vc in verified_claims:
        p1 = vc.get("verification_pass_1") or {}
        if p1.get("verification_method") and p1.get("verification_method") != "none":
            backends_used.add(str(p1["verification_method"]))
        if p1.get("provider"):
            actual_providers.append(str(p1["provider"]))
            if p1.get("model"):
                actual_models.append(str(p1["model"]))
        s2 = (vc.get("dual_verification") or {}).get("second_result") or {}
        if s2.get("verification_method") and s2.get("verification_method") != "none":
            backends_used.add(str(s2["verification_method"]))
        if s2.get("provider"):
            actual_providers.append(str(s2["provider"]))
            if s2.get("model"):
                actual_models.append(str(s2["model"]))

    llm_actually_used = bool(actual_providers)
    used_provider = actual_providers[-1] if actual_providers else None
    used_model = actual_models[-1] if actual_models else None

    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "decomposition_source": decomp_source,
        "retrieval_backend": "bm25_tfidf",
        "nli_backend": adapter.backend,
        "configured_llm_provider": configured_provider,
        "configured_llm_model": configured_model,
        "llm_actually_used": llm_actually_used,
        "llm_provider": used_provider,
        "llm_model": used_model,
        "verification_backends_used": sorted(backends_used),
        "online_lookup_enabled": allow_online_lookup,
        "direct_url_retrieval_enabled": eff_direct_url,
        "dual_verification_enabled": enable_dual_verification,
        "attribute_alignment_enabled": use_attribute_alignment,
        "max_claims_to_verify": max_claims_to_verify,
        "configuration": configuration_meta,
        "execution_stats": {
            "online_search_used": online_search_used,
            "direct_url_used": direct_url_used,
            "scholarly_sources_used": sorted(scholarly_sources_used),
            "dual_verification_selected_count": dual_selected,
            "dual_verification_completed_count": dual_completed,
            "dual_verification_agreement_count": dual_agreements,
            "dual_verification_disagreement_count": dual_disagreements,
        },
        "summary": summary,
        "claims": verified_claims,
        "citation_aggregations": citation_aggs,
        "sentence_corrections": sentence_corrections,
        "warnings": warnings,
    }
