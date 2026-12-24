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
    enable_dual_verification: bool = True,
    use_attribute_alignment: bool = True,
    sentence_limit: int | None = None,
    max_claims_to_verify: int | None = 50,
    provided_evidence_map: dict[str, dict[str, Any]] | None = None,
    search_fn: Callable[..., list[dict[str, Any]]] = search_multi_source,
) -> dict[str, Any]:
    """Run atomic decomposition, attribution, classification, retrieval, verification, dual-check & aggregation."""
    adapter = nli_adapter or NLIAdapter()
    warnings: list[str] = []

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

    verified_claims: list[dict[str, Any]] = []
    verified_budget = max_claims_to_verify if max_claims_to_verify is not None else 10**9
    verified_so_far = 0

    for claim in classified:
        record = dict(claim)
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
            verified_claims.append(record)
            continue

        if verified_so_far >= verified_budget:
            record["verification_pass_1"] = {
                "verdict": None,
                "processing_status": ProcessingStatus.NOT_EVALUATED.value,
                "explanation": f"Deferred by max_claims_to_verify limit ({max_claims_to_verify}).",
            }
            record["dual_verification"] = None
            record["final_verdict"] = None
            record["recommended_sources"] = []
            verified_claims.append(record)
            continue

        verified_so_far += 1
        claim_text = str(record.get("atomic_claim_text", ""))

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
                        cache_dir=cache_dir,
                        provided_evidence_map=provided_evidence_map,
                        search_fn=search_fn,
                    )
                    resolved_ref_cache[rid] = resolved
                    if resolved["status"] == "AVAILABLE":
                        ref_chunk_cache[rid] = chunk_pages(
                            resolved["pages"],
                            paper_id=f"ref:{rid}",
                            doi=resolved.get("doi"),
                            source_url=resolved.get("url"),
                            source_title=resolved.get("title"),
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
                secondary_passages = None
                if allow_online_lookup:
                    alt_hits = search_fn(
                        claim_text,
                        sources=SCHOLARLY_SOURCES,
                        max_per_source=1,
                        cache_dir=cache_dir,
                    )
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

    citation_aggs = aggregate_citation_verdicts(verified_claims)
    summary = build_verification_summary(stage2_result, verified_claims, citation_aggs)

    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "decomposition_source": decomp_source,
        "retrieval_backend": "bm25_tfidf",
        "nli_backend": adapter.backend,
        "llm_provider": getattr(llm, "last_used_provider", getattr(llm, "provider", None)) if llm else None,
        "llm_model": getattr(llm, "last_used_model", getattr(llm, "model", None)) if llm else None,
        "online_lookup_enabled": allow_online_lookup,
        "dual_verification_enabled": enable_dual_verification,
        "attribute_alignment_enabled": use_attribute_alignment,
        "summary": summary,
        "claims": verified_claims,
        "citation_aggregations": citation_aggs,
        "warnings": warnings,
    }
