"""Concise, researcher-friendly CiteGuard reports (JSON, Markdown, HTML, PDF).

All four formats are generated from a single shared `_build_concise_report_data`
builder so counts, verdicts, evidence quotes, links, and corrections stay 100%
consistent across every export while eliminating duplicated raw manuscript text
and bloated debug artifacts.
"""

from __future__ import annotations

import copy
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf


_ABS_LOCAL_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")

_FRIENDLY_VERDICT = {
    "SUPPORTED": "Supported",
    "CONTRADICTED": "Contradicted",
    "PARTIALLY_SUPPORTED": "Partially supported",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    "CONFLICTING_VERIFICATION": "Conflicting evidence",
    "SOURCE_UNAVAILABLE": "Source unavailable",
    "EXTRACTION_FAILED": "Processing error",
    "RETRIEVAL_FAILED": "Retrieval error",
    "NOT_EVALUATED": "Not evaluated",
}

_FRIENDLY_CORRECTION_STATUS = {
    "CORRECTED": "Corrected",
    "PARTIALLY_CORRECTED": "Partially corrected",
    "HUMAN_REVIEW_REQUIRED": "Requires human review",
    "NO_CORRECTION_AVAILABLE": "No safe correction available",
}


def _safe(value: Any, default: str = "N/A") -> str:
    if value is None or value == "":
        return default
    return str(value)


def _short_quote(text: Any, limit: int = 320) -> str:
    s = " ".join(str(text or "").split())
    if len(s) > limit:
        return s[: limit - 3] + "..."
    return s


def _sanitize_path(value: Any) -> Any:
    """Replace absolute local filesystem paths with basename only for exported reports."""
    if not isinstance(value, str) or not value:
        return value
    lowered = value.strip().lower()
    if lowered.startswith(("http://", "https://")):
        return value
    if _ABS_LOCAL_PATH_RE.match(value.strip()):
        return Path(value.replace("\\", "/")).name
    return value


def sanitize_report_for_export(result: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with local absolute paths redacted for safe sharing."""
    exported = copy.deepcopy(result)
    doc = exported.get("document")
    if isinstance(doc, dict):
        if "stored_path" in doc and doc["stored_path"]:
            doc["stored_path"] = _sanitize_path(doc["stored_path"])
    if "output_json_path" in exported and exported["output_json_path"]:
        exported["output_json_path"] = _sanitize_path(exported["output_json_path"])
    ver = exported.get("verification")
    if isinstance(ver, dict):
        for claim in ver.get("claims") or []:
            p1 = claim.get("verification_pass_1")
            if isinstance(p1, dict) and p1.get("evidence_url"):
                p1["evidence_url"] = _sanitize_path(p1["evidence_url"])
            s2 = (claim.get("dual_verification") or {}).get("second_result")
            if isinstance(s2, dict) and s2.get("evidence_url"):
                s2["evidence_url"] = _sanitize_path(s2["evidence_url"])
    return exported


def _is_deferred(claim: dict[str, Any]) -> bool:
    if claim.get("claim_class") not in ("CITED_FACTUAL", "UNCITED_FACTUAL"):
        return False
    p1 = claim.get("verification_pass_1") or {}
    return bool(claim.get("deferred_by_limit")) or bool(claim.get("paused_by_provider")) or (
        p1.get("processing_status") == "NOT_EVALUATED"
    )


def _claim_status_key(claim: dict[str, Any]) -> str:
    p1 = claim.get("verification_pass_1") or {}
    return str(claim.get("final_verdict") or p1.get("processing_status") or "NOT_EVALUATED")


def _compact_claim(claim: dict[str, Any]) -> dict[str, Any]:
    p1 = claim.get("verification_pass_1") or {}
    raw_url = p1.get("evidence_url")
    safe_url = _sanitize_path(raw_url) if raw_url else None
    dual = claim.get("dual_verification") or {}
    rec_sources = []
    for s in (claim.get("recommended_sources") or [])[:3]:
        rec_sources.append(
            {
                "source": s.get("source"),
                "title": s.get("title"),
                "year": s.get("year"),
                "doi": s.get("doi"),
                "url": _sanitize_path(s.get("url")) if s.get("url") else None,
            }
        )
    pass1_compact = {
        "processing_status": p1.get("processing_status"),
        "availability_level": p1.get("availability_level"),
        "evidence_source_title": p1.get("evidence_source_title"),
        "evidence_doi": p1.get("evidence_doi"),
        "evidence_page": p1.get("evidence_page"),
        "evidence_url": safe_url,
        "evidence_authors": p1.get("evidence_authors"),
        "evidence_publication_date": p1.get("evidence_publication_date"),
        "evidence_quote": _short_quote(p1.get("evidence_quote")) if p1.get("evidence_quote") else "",
        "quote_verified_in_source": p1.get("quote_verified_in_source"),
        "mismatch_categories": list(p1.get("mismatch_categories") or []),
        "explanation": p1.get("explanation"),
        "correction_suggestion": p1.get("correction_suggestion"),
    }
    dual_compact = None
    if dual.get("triggered"):
        s2 = dual.get("second_result") or {}
        dual_compact = {
            "triggered": True,
            "agreement_status": dual.get("agreement_status"),
            "evidence_independence": dual.get("evidence_independence"),
            "model_independence": dual.get("model_independence"),
            "second_verdict": s2.get("verdict"),
            "note": dual.get("note"),
        }
    return {
        "atomic_claim_id": claim.get("atomic_claim_id"),
        "claim_class": claim.get("claim_class"),
        "atomic_claim_text": claim.get("atomic_claim_text"),
        "original_sentence": claim.get("original_sentence"),
        "page_number": claim.get("page_number"),
        "paragraph_id": claim.get("paragraph_id"),
        "attributed_citation_markers": list(claim.get("attributed_citation_markers") or []),
        "attributed_reference_ids": list(claim.get("attributed_reference_ids") or []),
        "attribution_status": claim.get("attribution_status"),
        "final_verdict": claim.get("final_verdict"),
        "deferred_by_limit": bool(claim.get("deferred_by_limit")),
        "paused_by_provider": bool(claim.get("paused_by_provider")),
        "classification_reason": claim.get("classification_reason"),
        "verification_pass_1": pass1_compact,
        "dual_verification": dual_compact,
        "recommended_sources": rec_sources,
    }


def _build_concise_report_data(result: dict[str, Any]) -> dict[str, Any]:
    """Single source of truth used by JSON, Markdown, HTML, and PDF exports."""
    sanitized = sanitize_report_for_export(result)
    doc = sanitized.get("document") or {}
    ver = sanitized.get("verification") or {}
    raw_claims = ver.get("claims") or []

    eligible = [c for c in raw_claims if c.get("claim_class") in ("CITED_FACTUAL", "UNCITED_FACTUAL")]
    evaluated = [c for c in eligible if not _is_deferred(c)]
    deferred = [c for c in eligible if _is_deferred(c)]
    uncited = [c for c in eligible if c.get("claim_class") == "UNCITED_FACTUAL"]
    non_factual = [c for c in raw_claims if c.get("claim_class") == "NON_FACTUAL"]
    manual_review = [c for c in raw_claims if c.get("claim_class") == "CLASSIFICATION_UNCERTAIN"]

    # Compute exact counts directly from claim records (single source of truth).
    supported = contradicted = partially_supported = insufficient = conflicting = unavailable = failures = 0
    for c in evaluated:
        p1 = c.get("verification_pass_1") or {}
        st_code = p1.get("processing_status")
        if st_code == "SOURCE_UNAVAILABLE":
            unavailable += 1
            continue
        if st_code in ("EXTRACTION_FAILED", "RETRIEVAL_FAILED"):
            failures += 1
            continue
        fv = c.get("final_verdict") or p1.get("verdict")
        if fv == "SUPPORTED":
            supported += 1
        elif fv == "CONTRADICTED":
            contradicted += 1
        elif fv == "PARTIALLY_SUPPORTED":
            partially_supported += 1
        elif fv == "INSUFFICIENT_EVIDENCE":
            insufficient += 1
        elif fv == "CONFLICTING_VERIFICATION":
            conflicting += 1

    raw_summary = ver.get("summary") or {}
    aggs = ver.get("citation_aggregations") or []
    partially_supported_cites = sum(
        1 for a in aggs if a.get("citation_verdict") == "PARTIALLY_SUPPORTED"
    )
    conflicting_cites = sum(
        1 for a in aggs if a.get("citation_verdict") == "CONFLICTING_VERIFICATION"
    )

    summary = {
        "total_extracted_sentences": raw_summary.get("total_extracted_sentences", len(sanitized.get("sentences", []))),
        "total_atomic_claims": len(raw_claims),
        "eligible_factual_claims": len(eligible),
        "evaluated_claims": len(evaluated),
        "deferred_claims": len(deferred),
        "max_claims_to_verify": raw_summary.get("max_claims_to_verify", ver.get("max_claims_to_verify")),
        "cited_factual_claims": sum(1 for c in eligible if c.get("claim_class") == "CITED_FACTUAL"),
        "uncited_factual_claims": len(uncited),
        "excluded_non_factual_statements": len(non_factual),
        "classification_uncertain_statements": len(manual_review),
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "partially_supported_claims": partially_supported,
        "insufficient_evidence_claims": insufficient,
        "conflicting_verification_claims": conflicting,
        "partially_supported_citations": partially_supported_cites,
        "conflicting_citations": conflicting_cites,
        "unavailable_sources": unavailable,
        "processing_failures": failures,
        "complete": len(deferred) == 0 and failures == 0,
    }

    # Partition compact claims for researcher-focused sections.
    compact_eligible = [_compact_claim(c) for c in eligible]
    issues = [
        c
        for c in compact_eligible
        if not c["deferred_by_limit"]
        and not c["paused_by_provider"]
        and _claim_status_key(c) in ("CONTRADICTED", "PARTIALLY_SUPPORTED", "CONFLICTING_VERIFICATION")
    ]
    issue_ids = {c["atomic_claim_id"] for c in issues}
    missing_citations = [c for c in compact_eligible if c["claim_class"] == "UNCITED_FACTUAL"]
    missing_ids = {c["atomic_claim_id"] for c in missing_citations}
    other_evaluated = [
        c
        for c in compact_eligible
        if not c["deferred_by_limit"]
        and not c["paused_by_provider"]
        and c["atomic_claim_id"] not in issue_ids
        and c["atomic_claim_id"] not in missing_ids
    ]
    deferred_compact = [c for c in compact_eligible if c["deferred_by_limit"] or c["paused_by_provider"]]

    # Concise sentence improvements
    corrections_compact = []
    for sc in ver.get("sentence_corrections") or []:
        corrections_compact.append(
            {
                "original_sentence_id": sc.get("original_sentence_id"),
                "page_number": sc.get("page_number"),
                "original_sentence": sc.get("original_sentence"),
                "suggested_corrected_sentence": sc.get("suggested_corrected_sentence"),
                "correction_status": sc.get("correction_status"),
                "citation_markers": list(sc.get("citation_markers") or []),
                "mismatch_categories": list(sc.get("mismatch_categories") or []),
                "notes": list(sc.get("notes") or []),
            }
        )

    # Concise reference review
    ref_lookup = {
        str(r.get("reference_id")): r
        for r in (sanitized.get("references") or [])
        if r.get("reference_id") is not None
    }
    references_review = []
    for agg in aggs:
        rids = [str(x) for x in (agg.get("reference_ids") or [])]
        title = ""
        for rid in rids:
            t = (ref_lookup.get(rid) or {}).get("title")
            if t:
                title = str(t)
                break
        references_review.append(
            {
                "citation_marker": agg.get("citation_marker"),
                "reference_ids": rids,
                "title": title or "Untitled reference",
                "citation_verdict": agg.get("citation_verdict"),
                "processing_status": agg.get("processing_status"),
                "atomic_claim_count": agg.get("atomic_claim_count", 0),
                "completed_claim_count": agg.get("completed_claim_count", 0),
                "unavailable_claim_count": agg.get("unavailable_claim_count", 0),
                "mismatch_categories": list(agg.get("mismatch_categories") or []),
            }
        )

    manual_review_compact = [
        {
            "atomic_claim_id": c.get("atomic_claim_id"),
            "page_number": c.get("page_number"),
            "statement": c.get("atomic_claim_text"),
            "reason": c.get("classification_reason") or "Uncertain whether this statement is factual.",
        }
        for c in manual_review
    ]

    all_warnings = list(dict.fromkeys(list(sanitized.get("warnings") or []) + list(ver.get("warnings") or [])))

    # Compact Stage 3A claim-processing status (never hides partial failures!)
    raw_cp = sanitized.get("claim_processing")
    cp_summary: dict[str, Any] | None = None
    stage3a_complete = True
    if isinstance(raw_cp, dict):
        cp_failed = int(raw_cp.get("sentences_failed") or 0)
        cp_remaining = int(raw_cp.get("remaining_sentences") or 0)
        cp_partial = bool(raw_cp.get("partial_processing") or cp_failed > 0 or cp_remaining > 0)
        stage3a_complete = not cp_partial
        cp_summary = {
            "partial_processing": cp_partial,
            "claim_identification_complete": stage3a_complete,
            "sentences_attempted": raw_cp.get("sentences_attempted"),
            "sentences_successfully_analysed": raw_cp.get("sentences_successfully_analysed"),
            "sentences_failed": cp_failed,
            "remaining_sentences": cp_remaining,
            "atomic_claim_count": raw_cp.get("atomic_claim_count"),
            "llm_actually_used": bool(raw_cp.get("llm_actually_used", False)),
            "provider": raw_cp.get("provider"),
            "model": raw_cp.get("model"),
        }
        if cp_partial:
            all_warnings.append(
                f"Stage 3A claim processing was incomplete ({cp_failed} sentence(s) failed, {cp_remaining} remaining)."
            )

    raw_cfg = ver.get("configuration") or sanitized.get("configuration")
    pilot_active = bool(
        (isinstance(raw_cfg, dict) and (raw_cfg.get("effective") or {}).get("pilot_mode"))
        or (isinstance(raw_cp, dict) and raw_cp.get("pilot_mode"))
    )
    ver_executed = bool(ver) and (
        not isinstance(raw_cfg, dict)
        or (raw_cfg.get("effective") or {}).get("run_verification", True)
    )
    overall_complete = bool(summary["complete"] and stage3a_complete and not pilot_active and ver_executed)
    summary["verification_executed"] = ver_executed
    summary["claim_identification_complete"] = stage3a_complete
    summary["pilot_mode"] = pilot_active
    summary["overall_analysis_complete"] = overall_complete
    summary["complete"] = overall_complete
    if not ver_executed:
        all_warnings.append("End-to-end verification was not executed (preparation-only run).")
    if pilot_active:
        all_warnings.append("Pilot mode was enabled (first 20 sentences only); this is NOT a complete paper verification.")

    return {
        "schema_version": sanitized.get("schema_version"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sanitized.get("source_sha256"),
        "output_json_path": sanitized.get("output_json_path"),
        "document": {
            "original_filename": doc.get("original_filename"),
            "stored_path": doc.get("stored_path"),
            "page_count": doc.get("page_count"),
            "title": doc.get("title"),
            "authors": doc.get("authors"),
        },
        "configuration": raw_cfg,
        "claim_processing": cp_summary,
        "overall_analysis_complete": overall_complete,
        "verification": {
            "schema_version": ver.get("schema_version"),
            "decomposition_source": ver.get("decomposition_source"),
            "retrieval_backend": ver.get("retrieval_backend"),
            "nli_backend": ver.get("nli_backend"),
            "llm_actually_used": bool(ver.get("llm_actually_used", False)),
            "llm_provider": ver.get("llm_provider"),
            "llm_model": ver.get("llm_model"),
            "configured_llm_provider": ver.get("configured_llm_provider"),
            "configured_llm_model": ver.get("configured_llm_model"),
            "execution_stats": ver.get("execution_stats"),
            "max_claims_to_verify": summary["max_claims_to_verify"],
            "summary": summary,
            "claims": compact_eligible,
            "issues": issues,
            "missing_citations": missing_citations,
            "other_evaluated": other_evaluated,
            "deferred_claims": deferred_compact,
            "citation_aggregations": references_review,
            "sentence_corrections": corrections_compact,
            "manual_review_statements": manual_review_compact,
            "warnings": all_warnings,
        },
    }


def render_json_report(result: dict[str, Any]) -> bytes:
    """Serialize concise, machine-readable verification report without duplicate claim copies."""
    report = _build_concise_report_data(result)
    ver = report["verification"]
    # Avoid duplicating the same claim dicts inside issues/missing/other/deferred lists.
    ver["issue_claim_ids"] = [c["atomic_claim_id"] for c in ver.pop("issues", [])]
    ver["missing_citation_claim_ids"] = [c["atomic_claim_id"] for c in ver.pop("missing_citations", [])]
    ver["other_evaluated_claim_ids"] = [c["atomic_claim_id"] for c in ver.pop("other_evaluated", [])]
    ver["deferred_claim_ids"] = [c["atomic_claim_id"] for c in ver.pop("deferred_claims", [])]
    return json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")


def render_markdown_report(result: dict[str, Any]) -> str:
    """Build a concise, 7-section human-readable Markdown research review report."""
    report = _build_concise_report_data(result)
    doc = report["document"]
    ver = report["verification"]
    s = ver["summary"]
    limit_label = _safe(s.get("max_claims_to_verify"), "Unlimited")

    lines: list[str] = [
        "# CiteGuard — Manuscript Verification Report",
        "",
        "> **Notice:** A supported result means the cited source aligns with the statement; it does not establish absolute scientific truth.",
        "",
        "## 1. Research Paper Summary",
        f"- **File:** {_safe(doc.get('original_filename'))}",
    ]
    if doc.get("title"):
        lines.append(f"- **Title:** {doc['title']}")
    if doc.get("authors"):
        lines.append(f"- **Authors:** {doc['authors']}")
    lines.extend([
        f"- **Pages:** {_safe(doc.get('page_count'))}",
        f"- **Analysis date (UTC):** {report['generated_at_utc']}",
        f"- **Eligible factual claims:** {s['eligible_factual_claims']}",
        f"- **Evaluated claims:** {s['evaluated_claims']} / {s['eligible_factual_claims']}",
        f"- **Configured max verification limit:** `{limit_label}`",
        f"- **Not evaluated (deferred/paused):** {s['deferred_claims']}",
        f"- **Supported:** {s['supported_claims']}",
        f"- **Contradicted:** {s['contradicted_claims']} | **Partially supported citations:** {s['partially_supported_citations']}",
        f"- **Insufficient evidence:** {s['insufficient_evidence_claims']}",
        f"- **Conflicting evidence:** {s['conflicting_verification_claims']}",
        f"- **Source unavailable:** {s['unavailable_sources']}",
        f"- **Claims needing citations (uncited factual):** {s['uncited_factual_claims']}",
        f"- **Statements requiring manual review:** {s['classification_uncertain_statements']}",
        f"- **Excluded non-factual statements:** {s['excluded_non_factual_statements']}",
        f"- **LLM actually used:** `{_safe(ver.get('llm_provider'), 'none')}` / `{_safe(ver.get('llm_model'), 'none')}` (`used={ver['llm_actually_used']}`)",
        f"- **Configured LLM (not necessarily called):** `{_safe(ver.get('configured_llm_provider'), 'none')}` / `{_safe(ver.get('configured_llm_model'), 'none')}`",
        "",
    ])
    if s.get("pilot_mode"):
        lines.append(
            "> **Pilot test run:** Only the first 20 sentences were analyzed. This is NOT a complete paper verification."
        )
        lines.append("")
    cp_meta = report.get("claim_processing")
    if isinstance(cp_meta, dict) and cp_meta.get("partial_processing"):
        lines.append(
            f"> **Incomplete claim processing:** {cp_meta.get('sentences_failed', 0)} sentence(s) failed "
            f"and {cp_meta.get('remaining_sentences', 0)} remained during Stage 3A. Overall analysis is incomplete."
        )
        lines.append("")
    if s["deferred_claims"] > 0:
        lines.append(
            f"> **Incomplete processing:** {s['deferred_claims']} eligible claim(s) were not evaluated yet."
        )
        lines.append("")

    # Section 2: Issues Requiring Attention
    lines.append("## 2. Issues Requiring Attention")
    if ver["issues"]:
        for c in ver["issues"]:
            p1 = c["verification_pass_1"]
            st_key = _claim_status_key(c)
            friendly = _FRIENDLY_VERDICT.get(st_key, st_key)
            markers = ", ".join(c["attributed_citation_markers"]) or "None"
            mm = ", ".join(p1.get("mismatch_categories") or [])
            lines.append(f"### `{_safe(c.get('atomic_claim_id'))}` (p.{_safe(c.get('page_number'))}) — **{friendly}**")
            lines.append(f"- **Original sentence:** {_safe(c.get('original_sentence'))}")
            lines.append(f"- **Citation:** {markers}")
            if mm:
                lines.append(f"- **Issue:** {mm}")
            if p1.get("explanation"):
                lines.append(f"- **Why:** {p1['explanation']}")
            if p1.get("evidence_source_title"):
                meta_bits = []
                if p1.get("evidence_authors"):
                    meta_bits.append(f"Authors: {p1['evidence_authors']}")
                if p1.get("evidence_publication_date"):
                    meta_bits.append(f"Date: {p1['evidence_publication_date']}")
                if p1.get("evidence_url"):
                    meta_bits.append(str(p1["evidence_url"]))
                meta_str = f" ({', '.join(meta_bits)})" if meta_bits else ""
                lines.append(f"- **Source:** {p1['evidence_source_title']}{meta_str}")
            elif p1.get("evidence_url"):
                lines.append(f"- **Source link:** {p1['evidence_url']}")
            if p1.get("evidence_quote"):
                lines.append(f"- **Evidence quote:** \"{p1['evidence_quote']}\"")
            if p1.get("correction_suggestion"):
                lines.append(f"- **Suggested correction:** {p1['correction_suggestion']}")
            else:
                lines.append("- **Suggested correction:** Human review required before editing.")
            lines.append("")
    else:
        lines.append("_No contradicted, partially supported, or conflicting claims detected among evaluated claims._")
        lines.append("")

    # Section 3: Claims That May Need Citations
    lines.append("## 3. Claims That May Need Citations")
    if ver["missing_citations"]:
        for c in ver["missing_citations"]:
            srcs = c.get("recommended_sources") or []
            src_txt = "; ".join(
                f"{_safe(x.get('title'))} ({_safe(x.get('url'), _safe(x.get('doi'), 'no link'))})"
                for x in srcs
            ) or "No verified supporting source found automatically"
            lines.append(
                f"- (p.{_safe(c.get('page_number'))}) {_safe(c.get('original_sentence'))} "
                f"— _Candidate sources:_ {src_txt}"
            )
    else:
        lines.append("_No uncited factual claims detected._")
    lines.append("")

    # Section 4: Suggested Sentence Improvements
    lines.append("## 4. Suggested Sentence Improvements")
    if ver["sentence_corrections"]:
        for sc in ver["sentence_corrections"]:
            st_lbl = _FRIENDLY_CORRECTION_STATUS.get(sc.get("correction_status") or "", _safe(sc.get("correction_status")))
            lines.append(f"### `{_safe(sc.get('original_sentence_id'))}` (p.{_safe(sc.get('page_number'))}) — **{st_lbl}**")
            lines.append(f"- **Original:** {_safe(sc.get('original_sentence'))}")
            lines.append(f"- **Suggested:** {_safe(sc.get('suggested_corrected_sentence'), 'Human review required — no safe automatic replacement.')}")
            if sc.get("notes"):
                lines.append(f"- **Notes:** {' '.join(sc['notes'][:2])}")
            lines.append("")
    else:
        lines.append("_No sentence-level improvements generated._")
    lines.append("")

    # Section 5: Reference Review (compatible with existing heading expectations)
    lines.append("## 5. Evaluated Cited Factual Claim Results & Reference Review")
    if ver["citation_aggregations"]:
        lines.append("| Citation | Source Title | Claims | Unavailable | Status |")
        lines.append("|---|---|---|---|---|")
        for ref in ver["citation_aggregations"]:
            st_lbl = _FRIENDLY_VERDICT.get(str(ref.get("citation_verdict") or ref.get("processing_status")), _safe(ref.get("citation_verdict"), "N/A"))
            lines.append(
                f"| `{_safe(ref.get('citation_marker'))}` | {_short_quote(ref.get('title'), 70)} | "
                f"{ref.get('atomic_claim_count', 0)} | {ref.get('unavailable_claim_count', 0)} | **{st_lbl}** |"
            )
    else:
        lines.append("_No citation-level references aggregated._")
    lines.append("")

    # Section 6: Other Verification Results (compact table of ALL remaining evaluated claims)
    lines.append("## 6. Other Verification Results")
    if ver["other_evaluated"]:
        lines.append("| ID | Page | Claim | Citation | Result |")
        lines.append("|---|---|---|---|---|")
        for c in ver["other_evaluated"]:
            st_key = _claim_status_key(c)
            friendly = _FRIENDLY_VERDICT.get(st_key, st_key)
            markers = ", ".join(c["attributed_citation_markers"]) or "None"
            claim_short = _short_quote(c.get("atomic_claim_text"), 110).replace("|", "/")
            lines.append(f"| `{_safe(c.get('atomic_claim_id'))}` | {_safe(c.get('page_number'))} | {claim_short} | {markers} | {friendly} |")
    else:
        lines.append("_No additional evaluated claims._")
    lines.append("")

    # Deferred / Not Evaluated section (preserves exact wording for tests)
    if ver["deferred_claims"]:
        lines.append("## 6B. Not Evaluated Claims (Deferred by Verification Limit)")
        lines.append(
            f"> _{len(ver['deferred_claims'])} eligible claim(s) were not evaluated._"
        )
        lines.append("")
        for c in ver["deferred_claims"]:
            p1 = c["verification_pass_1"]
            markers = ", ".join(c["attributed_citation_markers"]) or "None"
            lines.append(
                f"- `{_safe(c.get('atomic_claim_id'))}` (p.{_safe(c.get('page_number'))}) — **NOT_EVALUATED**: "
                f"{_short_quote(c.get('atomic_claim_text'), 140)} | Citations: {markers} | "
                f"Reason: {_safe(p1.get('explanation'), 'Not evaluated because the configured maximum verification limit was reached.')}"
            )
        lines.append("")

    # Section 7: Limitations and Incomplete Processing
    lines.append("## 7. Limitations and Incomplete Processing")
    lines.append(f"- **Source unavailable:** {s['unavailable_sources']} claim(s) (never treated as contradicted).")
    lines.append(f"- **Insufficient evidence:** {s['insufficient_evidence_claims']} claim(s).")
    lines.append(f"- **Conflicting evidence:** {s['conflicting_verification_claims']} claim(s).")
    lines.append(f"- **Not evaluated:** {s['deferred_claims']} claim(s).")
    lines.append(f"- **Processing failures:** {s['processing_failures']} claim(s).")
    if ver["manual_review_statements"]:
        lines.append(f"- **Statements requiring manual review:** {len(ver['manual_review_statements'])}.")
    for w in ver["warnings"]:
        lines.append(f"- **Warning:** {w}")
    lines.append("")
    return "\n".join(lines)


def render_html_report(result: dict[str, Any]) -> str:
    """Build a clean, concise, standalone HTML report without duplicate raw Markdown dumps."""
    report = _build_concise_report_data(result)
    doc = report["document"]
    ver = report["verification"]
    s = ver["summary"]
    doc_name = html.escape(_safe(doc.get("original_filename"), "Manuscript"))

    def _badge(val: Any) -> str:
        raw = str(val or "NOT_EVALUATED")
        label = _FRIENDLY_VERDICT.get(raw, _FRIENDLY_CORRECTION_STATUS.get(raw, raw))
        color = {
            "SUPPORTED": "#166534",
            "CORRECTED": "#166534",
            "CONTRADICTED": "#991b1b",
            "PARTIALLY_SUPPORTED": "#9a3412",
            "PARTIALLY_CORRECTED": "#9a3412",
            "INSUFFICIENT_EVIDENCE": "#854d0e",
            "CONFLICTING_VERIFICATION": "#6b21a8",
            "HUMAN_REVIEW_REQUIRED": "#6b21a8",
            "SOURCE_UNAVAILABLE": "#374151",
        }.get(raw, "#374151")
        return f'<span class="badge" style="background:{color};">{html.escape(label)}</span>'

    def _issue_rows(items: list[dict[str, Any]]) -> str:
        if not items:
            return "<p><em>None found.</em></p>"
        rows = []
        for c in items:
            p1 = c["verification_pass_1"]
            fv = c.get("final_verdict") or p1.get("processing_status")
            url = p1.get("evidence_url")
            src_html = html.escape(_safe(p1.get("evidence_source_title"), "—"))
            if url and str(url).startswith(("http://", "https://")):
                src_html = f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{src_html}</a>'
            rows.append(
                f"<tr><td><code>{html.escape(_safe(c.get('atomic_claim_id')))}</code> (p.{html.escape(_safe(c.get('page_number')))})</td>"
                f"<td>{html.escape(_safe(c.get('original_sentence')))}</td>"
                f"<td>{html.escape(', '.join(c['attributed_citation_markers']) or 'None')}</td>"
                f"<td>{_badge(fv)}<br><small>{html.escape(str(fv))}</small></td>"
                f"<td>{html.escape(_safe(p1.get('explanation'), ''))}"
                + (f"<br><em>Quote:</em> \"{html.escape(p1['evidence_quote'])}\"" if p1.get("evidence_quote") else "")
                + f"<br><small>Source: {src_html}</small></td>"
                f"<td>{html.escape(_safe(p1.get('correction_suggestion'), 'Human review required.'))}</td></tr>"
            )
        return (
            "<table><thead><tr><th>Claim</th><th>Original Sentence</th><th>Citation</th>"
            "<th>Verdict</th><th>Evidence &amp; Why</th><th>Suggestion</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )

    other_rows = []
    for c in ver["other_evaluated"]:
        st_key = _claim_status_key(c)
        other_rows.append(
            f"<tr><td><code>{html.escape(_safe(c.get('atomic_claim_id')))}</code></td>"
            f"<td>{html.escape(_safe(c.get('page_number')))}</td>"
            f"<td>{html.escape(_short_quote(c.get('atomic_claim_text'), 140))}</td>"
            f"<td>{html.escape(', '.join(c['attributed_citation_markers']) or 'None')}</td>"
            f"<td>{_badge(st_key)}</td></tr>"
        )
    other_html = (
        "<table><thead><tr><th>ID</th><th>Page</th><th>Claim</th><th>Citation</th><th>Result</th></tr></thead><tbody>"
        + "".join(other_rows)
        + "</tbody></table>"
        if other_rows
        else "<p><em>No additional evaluated claims.</em></p>"
    )

    corr_rows = []
    for sc in ver["sentence_corrections"]:
        corr_rows.append(
            f"<tr><td>p.{html.escape(_safe(sc.get('page_number')))}</td>"
            f"<td>{html.escape(_safe(sc.get('original_sentence')))}</td>"
            f"<td>{html.escape(_safe(sc.get('suggested_corrected_sentence'), 'Human review required.'))}</td>"
            f"<td>{_badge(sc.get('correction_status'))}</td></tr>"
        )
    corr_html = (
        "<table><thead><tr><th>Page</th><th>Original Sentence</th><th>Suggested Improvement</th><th>Status</th></tr></thead><tbody>"
        + "".join(corr_rows)
        + "</tbody></table>"
        if corr_rows
        else "<p><em>No sentence-level improvements generated.</em></p>"
    )

    deferred_html = ""
    if ver["deferred_claims"]:
        d_rows = []
        for c in ver["deferred_claims"]:
            p1 = c["verification_pass_1"]
            d_rows.append(
                f"<tr><td><code>{html.escape(_safe(c.get('atomic_claim_id')))}</code></td>"
                f"<td>{html.escape(_short_quote(c.get('atomic_claim_text'), 140))}</td>"
                f"<td>{html.escape(', '.join(c['attributed_citation_markers']) or 'None')}</td>"
                f"<td>{html.escape(_safe(p1.get('explanation'), 'Not evaluated.'))}</td></tr>"
            )
        deferred_html = (
            "<h2>Not Evaluated Claims (Deferred by Verification Limit)</h2>"
            "<table><thead><tr><th>ID</th><th>Claim</th><th>Citation</th><th>Reason</th></tr></thead><tbody>"
            + "".join(d_rows)
            + "</tbody></table>"
        )

    warn_parts = []
    if s.get("pilot_mode"):
        warn_parts.append("Pilot test run (first 20 sentences only — not complete paper verification).")
    cp_meta = report.get("claim_processing")
    if isinstance(cp_meta, dict) and cp_meta.get("partial_processing"):
        warn_parts.append(
            f"Stage 3A claim processing was incomplete ({cp_meta.get('sentences_failed', 0)} failed, "
            f"{cp_meta.get('remaining_sentences', 0)} remaining)."
        )
    if s["deferred_claims"] > 0:
        warn_parts.append(f"{s['deferred_claims']} eligible claim(s) were not evaluated.")
    incomplete_banner = (
        f'<div class="warn"><strong>Incomplete processing:</strong> {" ".join(warn_parts)}</div>'
        if warn_parts
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CiteGuard Report — {doc_name}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px auto; max-width: 1080px; color: #1f2937; line-height: 1.45; padding: 0 16px; }}
  h1 {{ margin-bottom: 4px; color: #111827; }}
  h2 {{ margin-top: 28px; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }}
  .disclaimer {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; margin: 12px 0 18px; font-size: 13px; }}
  .warn {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 10px 14px; margin: 12px 0 18px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 20px; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 12px; background: #fff; }}
  .card .num {{ font-size: 22px; font-weight: bold; color: #111827; }}
  .card .lbl {{ font-size: 12px; color: #4b5563; }}
  .badge {{ color: #fff; padding: 2px 8px; border-radius: 10px; font-size: 12px; display: inline-block; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 18px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #f9fafb; }}
  a {{ color: #2563eb; text-decoration: none; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
  <h1>CiteGuard — Research Paper Review</h1>
  <div><strong>Manuscript:</strong> {doc_name} · <strong>Pages:</strong> {html.escape(_safe(doc.get('page_count')))} · <strong>Generated:</strong> {html.escape(report['generated_at_utc'][:19])} UTC</div>
  <div class="disclaimer">A supported verdict means the cited source supports the claim; it does not establish absolute scientific truth.</div>
  {incomplete_banner}
  <div class="grid">
    <div class="card"><div class="num">{s['eligible_factual_claims']}</div><div class="lbl">Eligible claims</div></div>
    <div class="card"><div class="num">{s['evaluated_claims']}</div><div class="lbl">Evaluated</div></div>
    <div class="card"><div class="num">{s['supported_claims']}</div><div class="lbl">Supported</div></div>
    <div class="card"><div class="num">{s['contradicted_claims']}</div><div class="lbl">Contradicted</div></div>
    <div class="card"><div class="num">{s['insufficient_evidence_claims']}</div><div class="lbl">Insufficient evidence</div></div>
    <div class="card"><div class="num">{s['unavailable_sources']}</div><div class="lbl">Source unavailable</div></div>
    <div class="card"><div class="num">{s['uncited_factual_claims']}</div><div class="lbl">Needs citations</div></div>
    <div class="card"><div class="num">{s['deferred_claims']}</div><div class="lbl">Not evaluated</div></div>
  </div>
  <h2>Evaluated Claim-Level Verification Results</h2>
  <h3>Issues Requiring Attention ({len(ver['issues'])})</h3>
  {_issue_rows(ver['issues'])}
  <h2>Claims That May Need Citations ({len(ver['missing_citations'])})</h2>
  <p>{'No uncited factual claims detected.' if not ver['missing_citations'] else f'{len(ver["missing_citations"])} uncited factual statement(s) identified for review.'}</p>
  <h2>Suggested Sentence Improvements ({len(ver['sentence_corrections'])})</h2>
  {corr_html}
  <h2>Other Verification Results ({len(ver['other_evaluated'])})</h2>
  {other_html}
  {deferred_html}
</body>
</html>"""


def render_pdf_report(result: dict[str, Any]) -> bytes:
    """Render a clean, paginated A4 PDF research review report with page numbers."""
    md_text = render_markdown_report(result)
    doc = pymupdf.open()
    try:
        margin = 44
        page_w, page_h = 595, 842  # A4
        usable_w = page_w - 2 * margin
        y = margin
        page = doc.new_page(width=page_w, height=page_h)
        font_size = 8.8
        line_h = 12.0

        for raw_line in md_text.splitlines():
            clean_line = raw_line.replace("**", "").replace("`", "")
            if clean_line.startswith("# "):
                size = 13.5
                text = clean_line[2:].strip()
            elif clean_line.startswith("## "):
                size = 11.0
                text = clean_line[3:].strip()
                y += 5
            elif clean_line.startswith("### "):
                size = 9.5
                text = clean_line[4:].strip()
                y += 3
            else:
                size = font_size
                text = clean_line

            max_chars = max(42, int(usable_w / (size * 0.51)))
            chunks = [text[i : i + max_chars] for i in range(0, len(text), max_chars)] or [""]
            for chunk in chunks:
                if y + line_h > page_h - margin - 14:
                    page = doc.new_page(width=page_w, height=page_h)
                    y = margin
                page.insert_text((margin, y), chunk, fontsize=size, fontname="helv")
                y += max(line_h, size + 2.8)

        total_pages = len(doc)
        for idx, p in enumerate(doc, start=1):
            p.insert_text(
                (page_w / 2 - 28, page_h - 22),
                f"Page {idx} of {total_pages}",
                fontsize=8.0,
                fontname="helv",
            )
        return doc.tobytes()
    finally:
        doc.close()
