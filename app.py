"""Streamlit interface for CiteGuard's Stage 2 PDF processing workflow."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import streamlit as st
from ui.theme import (
    CITEGUARD_LOGO_SVG,
    build_theme_css,
    render_inline_diff_html,
    render_verdict_pill,
    render_workflow_strip_html,
)

from config.processing_config import (
    DEFAULT_BATCH_SIZE,
    MAX_BATCH_SIZE,
    MIN_BATCH_SIZE,
    resolve_processing_config,
)
from config.settings import (
    APP_NAME,
    BENCHMARKS_DIR,
    CACHE_DIR,
    CHECKPOINT_DIR,
    PROCESSED_DIR,
    REFERENCE_PDFS_DIR,
    UPLOADS_DIR,
)
from modules.pdf_processing.pipeline import process_manuscript
from modules.pdf_processing.processor import PDFProcessingError
from modules.pdf_processing.retention import (
    DEFAULT_MAX_PAPERS,
    can_access_result_path,
    get_storage_summary,
    list_retained_papers,
    register_paper_and_prune,
    sanitize_namespace,
)
from modules.pdf_processing.storage import save_processed_json, save_uploaded_pdf
from modules.claim_identification.claim_processor import (
    METADATA_FILTER_VERSION,
    process_claims,
)
from modules.claim_identification.llm_service import (
    LLMConfig,
    create_llm_client,
)
from modules.claim_identification.checkpoint import (
    configuration_key,
    migrate_legacy_result,
)
from modules.evaluation.baselines import (
    evaluate_claim_classification,
    evaluate_mismatch_benchmark,
)
from modules.llm_provider.llm_client import create_provider_manager
from modules.llm_provider.model_config import (
    PROVIDER_DEFAULTS,
    ProviderConfig,
    ProviderStackConfig,
)
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def _show_results(result: dict[str, Any]) -> None:
    """Render the clean 7-tab verification UI when verified, or Stage 2 extraction view otherwise."""
    if result.get("verification") is not None:
        st.subheader(result["document"]["original_filename"])
        _show_verification_section(result)
        return

    citations = result["citations"]
    references = result["references"]
    mapped_count = sum(citation["mapping_status"] == "mapped" for citation in citations)

    st.subheader(result["document"]["original_filename"])
    first_metrics = st.columns(3)
    first_metrics[0].metric("Total pages", result["document"]["page_count"])
    first_metrics[1].metric("Extracted sentences", len(result["sentences"]))
    first_metrics[2].metric("Citation occurrences", len(citations))
    second_metrics = st.columns(3)
    second_metrics[0].metric("Extracted references", len(references))
    second_metrics[1].metric("Mapped citations", mapped_count)
    second_metrics[2].metric("Citations needing review", len(result["unresolved_citations"]))

    text_tab, citation_tab, reference_tab, mapping_tab, warning_tab = st.tabs(
        [
            "Extracted Text",
            "Citation-Bearing Sentences",
            "References",
            "Citation Mapping",
            "Processing Warnings",
        ]
    )

    with text_tab:
        page_numbers = [page["page_number"] for page in result["pages"]]
        if page_numbers:
            selected_page = st.selectbox("Physical PDF page", page_numbers)
            page = result["pages"][selected_page - 1]
            st.text_area(
                "Cleaned extracted text",
                page["cleaned_text"],
                height=360,
                disabled=True,
            )
            with st.expander("Original extracted page text"):
                st.text(page["original_text"] or "(No extractable text on this page.)")
        else:
            st.info("No page text is available in this legacy result.")

    with citation_tab:
        if result["citation_bearing_sentences"]:
            for sentence in result["citation_bearing_sentences"]:
                with st.container(border=True):
                    st.write(sentence["sentence"])
                    st.caption(
                        f"PDF page {sentence['page_number']} · "
                        f"Citation(s): {', '.join(sentence['citation_ids'])}"
                    )
        else:
            st.info("No supported in-text citations were detected.")

    with reference_tab:
        if references:
            st.dataframe(
                [
                    {
                        "Reference ID": reference["reference_id"],
                        "Authors": reference["authors"],
                        "Year": reference["publication_year"],
                        "Title": reference["title"],
                        "DOI": reference["doi"],
                        "PDF pages": reference["source_page_range"],
                        "Original reference text": reference["original_text"],
                    }
                    for reference in references
                ],
                hide_index=True,
                alt="Extracted bibliography entries and their parsed metadata",
            )
        else:
            st.info("No bibliography entries were extracted.")

    with mapping_tab:
        if result["citation_to_reference_mappings"]:
            selected_status = st.segmented_control(
                "Mapping status",
                ["All", "Mapped", "Unresolved", "Partially mapped", "Ambiguous"],
                default="All",
                required=True,
                key="citation_mapping_status_filter",
            ) or "All"
            mapping_statuses = {
                "All": None,
                "Mapped": "mapped",
                "Unresolved": "unresolved",
                "Partially mapped": "partially_mapped",
                "Ambiguous": "ambiguous",
            }
            visible_mappings = [
                mapping
                for mapping in result["citation_to_reference_mappings"]
                if mapping["mapping_status"] == mapping_statuses[selected_status]
                or mapping_statuses[selected_status] is None
            ]
            st.dataframe(
                [
                    {
                        "Citation": mapping["citation_marker"],
                        "Sentence": mapping.get("associated_sentence", ""),
                        "PDF page": mapping.get("pdf_page_number"),
                        "Expected reference IDs": mapping.get(
                            "expected_reference_ids", mapping["reference_ids"]
                        ),
                        "Mapped IDs": mapping["mapped_reference_ids"],
                        "Unresolved IDs": mapping["unresolved_reference_ids"],
                        "Status": mapping["mapping_status"],
                        "Reason": mapping.get("mapping_reason"),
                    }
                    for mapping in visible_mappings
                ],
                hide_index=True,
                alt="Citation occurrences, mapping status, and reference matches",
            )
            if not visible_mappings:
                st.info("No citations have this mapping status.")
        else:
            st.info("No citation mappings are available.")

    with warning_tab:
        if result["warnings"]:
            for warning in result["warnings"]:
                st.warning(warning)
        publication_metadata = result.get("publication_metadata", [])
        if publication_metadata:
            st.subheader("Excluded publication metadata")
            st.dataframe(
                [
                    {
                        "Metadata category": segment["segment_category"].replace(
                            "_", " "
                        ).title(),
                        "Original text": segment["original_text"],
                        "PDF page": segment["page_number"],
                        "Reason for exclusion": segment["classification_reason"],
                    }
                    for segment in publication_metadata
                ],
                hide_index=True,
                alt="Publisher metadata excluded from manuscript citation detection",
            )
        uncertain_segments = result.get("uncertain_segments", [])
        if uncertain_segments:
            st.subheader("Uncertain content retained for review")
            st.dataframe(
                [
                    {
                        "Original text": segment["original_text"],
                        "PDF page": segment["page_number"],
                        "Reason": segment["classification_reason"],
                    }
                    for segment in uncertain_segments
                ],
                hide_index=True,
                alt="Unclassified text retained in scientific content for review",
            )
        unresolved = result.get("unresolved_citations", [])
        if unresolved:
            st.subheader("Unresolved and ambiguous citations")
            st.dataframe(
                [
                    {
                        "Original citation marker": citation["citation_marker"],
                        "Associated sentence": citation["associated_sentence"],
                        "PDF page": citation["pdf_page_number"],
                        "Mapping status": citation["mapping_status"],
                        "Expected reference IDs": citation.get(
                            "expected_reference_ids", citation["reference_ids"]
                        ),
                        "Mapped reference IDs": citation["mapped_reference_ids"],
                        "Reason": citation.get("mapping_reason"),
                    }
                    for citation in unresolved
                ],
                hide_index=True,
                alt="Unresolved and ambiguous citation occurrences with their context",
            )
        false_positives = result.get("false_positive_citations", [])
        if false_positives:
            st.subheader("Confirmed false positives")
            st.dataframe(
                [
                    {
                        "Original expression": citation["citation_marker"],
                        "Associated sentence": citation["associated_sentence"],
                        "PDF page": citation["pdf_page_number"],
                        "Classification": citation["classification"],
                        "Reason": citation["reason"],
                    }
                    for citation in false_positives
                ],
                hide_index=True,
                alt="Year expressions excluded as confirmed non-citation labels",
            )
        if (
            not result["warnings"]
            and not unresolved
            and not false_positives
            and not publication_metadata
            and not uncertain_segments
        ):
            st.success("No processing warnings.")

    json_path = result.get("output_json_path")
    if json_path and Path(json_path).is_file():
        st.download_button(
            "Download structured JSON",
            data=Path(json_path).read_bytes(),
            file_name=Path(json_path).name,
            mime="application/json",
            icon=":material/download:",
        )

    _show_verification_section(result)

    claim_data = result.get("claim_processing")
    st.divider()
    st.subheader("Claim Processing")
    if claim_data is None:
        st.info(
            "Stage 3A was not run. Enable LLM claim processing before processing "
            "the manuscript."
        )
    else:
        claim_metrics = st.columns(3)
        claim_metrics[0].metric(
            "Sentences attempted",
            claim_data["sentences_attempted"],
        )
        claim_metrics[1].metric(
            "Sentences successfully analysed",
            claim_data["sentences_successfully_analysed"],
        )
        claim_metrics[2].metric(
            "Sentences failed",
            claim_data["sentences_failed"],
        )
        claim_metrics_second = st.columns(3)
        claim_metrics_second[0].metric(
            "Factual candidate sentences",
            claim_data["factual_candidate_sentences"],
        )
        claim_metrics_second[1].metric(
            "Excluded sentences",
            claim_data["excluded_sentences"],
        )
        claim_metrics_second[2].metric(
            "Atomic claims",
            claim_data["atomic_claim_count"],
        )

        st.caption(
            f"LLM: {claim_data['provider']} · "
            f"Model: {claim_data['model']} · "
            f"Batch size: {claim_data['batch_size']} · "
            f"Cache hits: {claim_data.get('cache_hits', 0)}"
        )
        remaining = claim_data.get("remaining_sentences", 0)
        attempted = claim_data.get("sentences_attempted", 0)
        progress = (
            (attempted - remaining) / attempted
            if attempted > 0 else 1.0
        )
        st.progress(progress)
        st.caption(
            f"Logical API requests: {claim_data.get('logical_api_requests', 0)} · "
            f"Completed batches: {claim_data.get('completed_batches', 0)} · "
            f"Remaining sentences: {remaining}"
        )
        if claim_data.get("pilot_mode"):
            st.info(
                f"Pilot mode analysed the first "
                f"{claim_data['sentences_analyzed']} Stage 2 sentences."
            )
        if claim_data.get("partial_processing"):
            st.warning(
                f"Partial results preserved. "
                f"{len(claim_data['unprocessed_sentence_ids'])} sentence(s) "
                "could not be processed."
            )
        if claim_data["processing_warnings"]:
            for warning in claim_data["processing_warnings"]:
                st.warning(warning)

        atomic_claims = claim_data["atomic_claims"]
        if atomic_claims:
            for original_id in dict.fromkeys(
                claim["original_sentence_id"] for claim in atomic_claims
            ):
                matching = [
                    claim
                    for claim in atomic_claims
                    if claim["original_sentence_id"] == original_id
                ]
                with st.container(border=True):
                    st.markdown("**Original sentence**")
                    st.write(matching[0]["original_sentence"])
                    st.markdown("**Decomposed atomic claims**")
                    for claim in matching:
                        st.write(
                            f"- `{claim['atomic_claim_id']}` "
                            f"{claim['atomic_claim_text']}"
                        )
                    st.caption(
                        f"PDF page {matching[0]['page_number']} · "
                        f"Paragraph {matching[0]['paragraph_id']} · "
                        f"Status: {matching[0]['claim_identification_status']} "
                        f"({matching[0]['claim_type']})"
                    )
                    citation_markers = matching[0]["original_citation_markers"]
                    reference_ids = matching[0]["candidate_reference_ids"]
                    st.caption(
                        "Citation markers: "
                        + (", ".join(citation_markers) if citation_markers else "None")
                        + " · Candidate reference IDs: "
                        + (", ".join(reference_ids) if reference_ids else "None")
                    )
        else:
            st.info("No atomic claims were generated.")


def _show_verification_section(result: dict[str, Any]) -> None:
    """Render real computed Stage 3B–8 verification results and report downloads."""
    ver = result.get("verification")
    st.divider()
    st.subheader("Evidence Verification & Audit Report")
    if ver is None:
        st.info(
            "Verification pipeline has not been run for this result yet. "
            "Enable **Run end-to-end verification pipeline** before clicking "
            "**Process Manuscript**."
        )
        return

    summary = ver.get("summary") or {}
    claims = ver.get("claims") or []

    def _is_deferred(c: dict[str, Any]) -> bool:
        if c.get("claim_class") not in ("CITED_FACTUAL", "UNCITED_FACTUAL"):
            return False
        p1 = c.get("verification_pass_1") or {}
        return bool(c.get("deferred_by_limit")) or p1.get("processing_status") == "NOT_EVALUATED"

    cited_all = [c for c in claims if c.get("claim_class") == "CITED_FACTUAL"]
    uncited_all = [c for c in claims if c.get("claim_class") == "UNCITED_FACTUAL"]
    cited = [c for c in cited_all if not _is_deferred(c)]
    uncited = [c for c in uncited_all if not _is_deferred(c)]
    deferred_claims = [c for c in (cited_all + uncited_all) if _is_deferred(c)]
    excluded = [c for c in claims if c.get("claim_class") == "NON_FACTUAL"]
    uncertain = [c for c in claims if c.get("claim_class") == "CLASSIFICATION_UNCERTAIN"]
    aggs = ver.get("citation_aggregations") or []
    sentence_corrections = ver.get("sentence_corrections") or []

    eligible_count = summary.get("eligible_factual_claims", len(cited_all) + len(uncited_all))
    evaluated_count = summary.get("evaluated_claims", len(cited) + len(uncited))
    deferred_count = summary.get("deferred_claims", len(deferred_claims))
    limit_val = summary.get("max_claims_to_verify", ver.get("max_claims_to_verify"))

    # Partition actionable issues vs other claims
    def _is_fix_first(c: dict[str, Any]) -> bool:
        if _is_deferred(c):
            return False
        p1 = c.get("verification_pass_1") or {}
        fv = str(c.get("final_verdict") or p1.get("verdict") or "")
        return fv in ("CONTRADICTED", "PARTIALLY_SUPPORTED", "CONFLICTING_VERIFICATION") or bool(
            p1.get("mismatch_categories")
        )

    all_eligible = [c for c in (cited_all + uncited_all)]
    all_evaluated = [c for c in (cited + uncited)]
    fix_first = [c for c in all_evaluated if _is_fix_first(c)]

    # Prominent incomplete-processing banner when anything remains unevaluated
    if deferred_count > 0:
        st.info(
            f"**Verification progress:** {evaluated_count} of {eligible_count} eligible claims evaluated."
        )
        st.warning(
            f"{deferred_count} eligible claim(s) were not evaluated yet. "
            "Only evaluated claims are reflected in the verdict counts below."
        )
    else:
        st.caption(f"All {evaluated_count} eligible factual claims evaluated.")

    t_overview, t_fix, t_all, t_missing, t_improve, t_refs, t_dl = st.tabs(
        [
            "Overview",
            f"Fix First ({len(fix_first)})",
            f"All Claims ({len(all_eligible)})",
            f"Missing Citations ({len(uncited_all)})",
            f"Suggested Improvements ({len(sentence_corrections)})",
            f"References ({len(aggs)})",
            "Download Report",
        ]
    )

    _VERDICT_ICONS = {
        "SUPPORTED": "✅",
        "CONTRADICTED": "❌",
        "PARTIALLY_SUPPORTED": "🟠",
        "INSUFFICIENT_EVIDENCE": "🟡",
        "CONFLICTING_VERIFICATION": "⚠️",
        "SOURCE_UNAVAILABLE": "⚪",
        "HUMAN_REVIEW_REQUIRED": "🔍",
        "CORRECTED": "✅",
        "PARTIALLY_CORRECTED": "🟠",
        "NO_CORRECTION_AVAILABLE": "⚪",
        "NOT_EVALUATED": "—",
    }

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

    def _render_claim_card(c: dict[str, Any]) -> None:
        p1 = c.get("verification_pass_1") or {}
        dual = c.get("dual_verification") or {}
        raw_status = str(c.get("final_verdict") or p1.get("processing_status") or "NOT_EVALUATED")
        friendly_status = _FRIENDLY_VERDICT.get(raw_status, raw_status.replace("_", " ").capitalize())
        icon = _VERDICT_ICONS.get(raw_status, "•")
        markers = ", ".join(c.get("attributed_citation_markers") or []) or "None (uncited)"
        source_title = p1.get("evidence_source_title") or ""
        citation_line = f"{markers} — {source_title}" if source_title else markers
        mismatches = p1.get("mismatch_categories") or []

        with st.expander(f"{icon} **{friendly_status}** · {str(c.get('atomic_claim_text', ''))[:95]}"):
            # 1. Original claim
            st.markdown(f"**Original claim:** {c.get('atomic_claim_text')}")
            # 2. Citation
            st.markdown(f"**Citation:** {citation_line}")
            # 3. Verdict
            st.markdown(
                f"**Verdict:** {render_verdict_pill(raw_status, friendly_status)}",
                unsafe_allow_html=True,
            )
            # 4. Key evidence (one concise quote with source + relevance indicator)
            ev_rel = p1.get("evidence_relevance")
            rel_note = f" · Relevance: {str(ev_rel).capitalize()}" if ev_rel else ""
            if p1.get("evidence_quote"):
                short_quote = str(p1["evidence_quote"]).strip()
                if len(short_quote) > 360:
                    short_quote = short_quote[:357] + "..."
                src_label = f" ({source_title}{rel_note})" if source_title else (f" ({rel_note.lstrip(' · ')})" if rel_note else "")
                st.info(f"**Key evidence{src_label}:** \"{short_quote}\"")
            elif raw_status == "SOURCE_UNAVAILABLE":
                st.caption("**Key evidence:** Cited or scholarly source could not be accessed.")
            elif ev_rel == "LOW":
                st.caption("**Evidence relevance:** Low — human review required before relying on this source.")
            # 5. Main issue (only when a mismatch exists)
            if mismatches:
                readable_issues = ", ".join(m.replace("_", " ").capitalize() for m in mismatches)
                st.markdown(f"**Main issue:** {readable_issues}")
            # 6. Suggested correction (or honest human-review note)
            if p1.get("correction_suggestion"):
                st.success(f"**Suggested correction:** {p1['correction_suggestion']}")
            elif raw_status in ("CONTRADICTED", "INSUFFICIENT_EVIDENCE", "CONFLICTING_VERIFICATION"):
                st.caption("**Suggested correction:** Human review required before editing this claim.")

            if dual.get("triggered") and dual.get("agreement_status") == "DISAGREEMENT":
                st.warning(
                    "Disputed result: two verification passes disagreed. Human review is recommended."
                )

            # Optional technical details tucked out of the normal view
            with st.expander("Technical Details", expanded=False):
                st.markdown(
                    f"**Claim ID:** `{c.get('atomic_claim_id')}` · "
                    f"**Page:** {c.get('page_number')} · **Paragraph:** `{c.get('paragraph_id')}`"
                )
                st.markdown(f"**Original sentence:** {c.get('original_sentence')}")
                st.caption(
                    f"Ref IDs: {', '.join(c.get('attributed_reference_ids') or []) or 'None'} · "
                    f"Attribution: `{c.get('attribution_status')}` · "
                    f"Processing status: `{p1.get('processing_status')}` · "
                    f"Availability: `{p1.get('availability_level')}` · "
                    f"Quote verified: `{p1.get('quote_verified_in_source')}`"
                )
                if p1.get("evidence_doi") or p1.get("evidence_url") or p1.get("evidence_authors"):
                    meta_parts = [
                        f"DOI: {p1.get('evidence_doi') or 'N/A'}",
                        f"Page: {p1.get('evidence_page') or 'N/A'}",
                    ]
                    if p1.get("evidence_authors"):
                        meta_parts.append(f"Authors: {p1['evidence_authors']}")
                    if p1.get("evidence_publication_date"):
                        meta_parts.append(f"Date: {p1['evidence_publication_date']}")
                    st.caption("Source metadata: " + " · ".join(meta_parts))
                    if p1.get("evidence_url") and str(p1["evidence_url"]).startswith(("http://", "https://")):
                        st.caption(f"Source URL: {p1['evidence_url']}")
                if p1.get("explanation"):
                    st.write("**Detailed explanation:** " + str(p1["explanation"]))
                if p1.get("attribute_comparisons"):
                    st.markdown("**Scientific attribute comparisons**")
                    st.dataframe(p1["attribute_comparisons"], hide_index=True)
                if dual.get("triggered"):
                    s2 = dual.get("second_result") or {}
                    st.markdown("**Dual verification details**")
                    st.write(
                        f"Agreement: `{dual.get('agreement_status')}` · "
                        f"Evidence independence: `{dual.get('evidence_independence')}` · "
                        f"Model independence: `{dual.get('model_independence')}` · "
                        f"Pass 1: `{p1.get('verdict')}` · Pass 2: `{s2.get('verdict')}`"
                    )
                    if s2.get("explanation"):
                        st.caption(f"Pass 2 explanation: {s2.get('explanation')}")
                if c.get("recommended_sources"):
                    st.markdown("**Recommended scholarly sources**")
                    st.dataframe(c["recommended_sources"], hide_index=True)

    _CORR_LABELS = {
        "CORRECTED": "Corrected",
        "PARTIALLY_CORRECTED": "Partially corrected",
        "HUMAN_REVIEW_REQUIRED": "Requires human review",
        "NO_CORRECTION_AVAILABLE": "No safe correction available",
    }

    with t_overview:
        o1 = st.columns(4)
        o1[0].metric("Eligible factual claims", eligible_count)
        o1[1].metric("Supported", summary.get("supported_claims", 0))
        o1[2].metric("Contradicted", summary.get("contradicted_claims", 0))
        o1[3].metric("Needs more evidence", summary.get("insufficient_evidence_claims", 0))

        o2 = st.columns(4)
        o2[0].metric("Conflicting evidence", summary.get("conflicting_verification_claims", 0))
        o2[1].metric("Source unavailable", summary.get("unavailable_sources", 0))
        o2[2].metric("Processing failures", summary.get("processing_failures", 0))
        o2[3].metric("Not evaluated", deferred_count)

        o3 = st.columns(3)
        o3[0].metric("Missing citations", summary.get("uncited_factual_claims", 0))
        o3[1].metric("Manual review (uncertain)", summary.get("classification_uncertain_statements", 0))
        o3[2].metric("Excluded non-factual", summary.get("excluded_non_factual_statements", 0))

        if deferred_count == 0 and summary.get("processing_failures", 0) == 0:
            st.caption(
                f"Evaluation status: {evaluated_count} / {eligible_count} eligible factual claims evaluated. "
                "Manual review (uncertain classification) and excluded non-factual statements are counted separately. "
                "A supported verdict means the cited source aligns with the statement; it does not establish absolute scientific truth."
            )
        else:
            st.caption(
                f"Evaluation status: {evaluated_count} / {eligible_count} eligible factual claims evaluated "
                f"({deferred_count} not evaluated, {summary.get('processing_failures', 0)} processing failure(s)). "
                "A supported verdict means the cited source aligns with the statement; it does not establish absolute scientific truth."
            )

        # Real-data interactive charts (theme-aware colors, native Streamlit — zero extra deps)
        is_dark = bool(st.session_state.get("cg_dark_mode", False))
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.markdown("**Verification Verdict Distribution**")
            verdict_data = {
                "Supported": summary.get("supported_claims", 0),
                "Contradicted": summary.get("contradicted_claims", 0),
                "Needs evidence": summary.get("insufficient_evidence_claims", 0),
                "Conflicting": summary.get("conflicting_verification_claims", 0),
                "Unavailable": summary.get("unavailable_sources", 0),
                "Not evaluated": deferred_count,
            }
            if any(verdict_data.values()):
                st.bar_chart(verdict_data, color="#60A5FA" if is_dark else "#1D4ED8")
            else:
                st.info("No verification verdicts available yet.")
        with c_chart2:
            st.markdown("**Claim Classification Distribution**")
            class_data = {
                "Cited factual": summary.get("cited_factual_claims", 0),
                "Uncited factual": summary.get("uncited_factual_claims", 0),
                "Manual review": summary.get("classification_uncertain_statements", 0),
                "Excluded": summary.get("excluded_non_factual_statements", 0),
            }
            if any(class_data.values()):
                st.bar_chart(class_data, color="#A78BFA" if is_dark else "#6D28D9")
            else:
                st.info("No claim classification counts available yet.")

        # Colored verdict legend
        legend_html = " ".join([
            render_verdict_pill("SUPPORTED", "Supported"),
            render_verdict_pill("CONTRADICTED", "Contradicted"),
            render_verdict_pill("INSUFFICIENT_EVIDENCE", "Needs more evidence"),
            render_verdict_pill("CONFLICTING_VERIFICATION", "Conflicting evidence"),
            render_verdict_pill("SOURCE_UNAVAILABLE", "Source unavailable"),
            render_verdict_pill("NOT_EVALUATED", "Not evaluated"),
        ])
        st.markdown(legend_html, unsafe_allow_html=True)

    with t_fix:
        if fix_first:
            q_fix = st.text_input("Search issues", key="search_fix_first", placeholder="Filter by claim text or citation...")
            shown_fix = [
                c for c in fix_first
                if not q_fix or q_fix.lower() in str(c.get("atomic_claim_text", "")).lower()
                or q_fix.lower() in " ".join(c.get("attributed_citation_markers") or []).lower()
            ]
            for c in shown_fix:
                _render_claim_card(c)
        else:
            st.success("No contradicted, partially supported, or conflicting claims found among evaluated claims.")

    with t_all:
        col_f1, col_f2 = st.columns([2, 1])
        q_all = col_f1.text_input("Search all claims", key="search_all_claims", placeholder="Search claim text, sentence, or citation...")
        v_filter = col_f2.selectbox(
            "Filter by result",
            ["All (issues first)", "Supported", "Contradicted", "Insufficient evidence", "Conflicting evidence", "Source unavailable", "Not evaluated"],
            key="filter_all_claims_verdict",
        )
        _FILTER_MAP = {
            "Supported": "SUPPORTED",
            "Contradicted": "CONTRADICTED",
            "Insufficient evidence": "INSUFFICIENT_EVIDENCE",
            "Conflicting evidence": "CONFLICTING_VERIFICATION",
            "Source unavailable": "SOURCE_UNAVAILABLE",
            "Not evaluated": "NOT_EVALUATED",
        }
        filtered = []
        for c in all_eligible:
            p1 = c.get("verification_pass_1") or {}
            st_k = str(c.get("final_verdict") or p1.get("processing_status") or "NOT_EVALUATED")
            if v_filter != "All (issues first)" and st_k != _FILTER_MAP.get(v_filter):
                continue
            if q_all and q_all.lower() not in str(c.get("atomic_claim_text", "")).lower() and q_all.lower() not in " ".join(c.get("attributed_citation_markers") or []).lower():
                continue
            filtered.append(c)
        # Keep non-supported claims ahead of supported claims so problems stand out first
        filtered.sort(key=lambda x: (1 if str(x.get("final_verdict")) == "SUPPORTED" else 0, x.get("page_number") or 0))
        if filtered:
            st.caption(f"Showing {len(filtered)} of {len(all_eligible)} eligible claim(s).")
            for c in filtered:
                _render_claim_card(c)
        else:
            st.info("No eligible claims match the current filter.")

    with t_missing:
        st.markdown("#### Claims That May Need Citations")
        total_cites_detected = len(result.get("citations") or [])
        unresolved_cites = len(result.get("unresolved_citations") or [])
        total_refs_extracted = len(result.get("references") or [])
        if total_cites_detected == 0 and total_refs_extracted > 0:
            st.warning(
                f"{total_refs_extracted} bibliography reference(s) were extracted, but no in-text citation markers were recognized. "
                "This paper may use a citation format not yet recognized rather than truly lacking citations."
            )
        elif total_cites_detected == 0:
            st.info(
                "No in-text citation markers were detected in this manuscript. "
                "Verify manually whether the paper omits citations or uses an unrecognized format."
            )
        elif unresolved_cites > 0:
            st.caption(
                f"Note: {unresolved_cites} detected citation(s) could not be mapped to references. "
                "Candidate scholarly sources below are suggestions only — not verified citations."
            )
        if uncited_all:
            for c in uncited_all:
                p1 = c.get("verification_pass_1") or {}
                recs = c.get("recommended_sources") or []
                with st.expander(f"p.{c.get('page_number')} · {str(c.get('atomic_claim_text', ''))[:95]}"):
                    st.markdown(f"**Original statement:** {c.get('original_sentence')}")
                    st.caption("Identified as a factual statement without an attached citation.")
                    if recs:
                        st.markdown("**Candidate scholarly sources (review before citing):**")
                        for s in recs[:3]:
                            link = s.get("url") or (f"https://doi.org/{s['doi']}" if s.get("doi") else "")
                            title_txt = s.get("title") or "Untitled"
                            st.write(f"- {title_txt}" + (f" — {link}" if link else ""))
                    else:
                        st.caption("No verified supporting source found automatically.")
        else:
            st.info("No uncited factual claims were detected.")

    with t_improve:
        if sentence_corrections:
            st.caption(
                "Suggested improvements are based strictly on retrieved evidence and never overwrite your uploaded paper. "
                "Always review before editing."
            )
            for sc in sentence_corrections:
                status = sc.get("correction_status") or "NO_CORRECTION_AVAILABLE"
                friendly_sc = _CORR_LABELS.get(status, status)
                sc_icon = _VERDICT_ICONS.get(str(status), "•")
                with st.expander(f"{sc_icon} p.{sc.get('page_number')} · **{friendly_sc}** · {str(sc.get('original_sentence', ''))[:85]}"):
                    col_orig, col_corr = st.columns(2)
                    with col_orig:
                        st.markdown("**Original sentence**")
                        st.write(sc.get("original_sentence"))
                    with col_corr:
                        st.markdown("**Suggested revised sentence**")
                        if sc.get("suggested_corrected_sentence"):
                            st.success(sc["suggested_corrected_sentence"])
                            if sc.get("original_sentence") and sc["suggested_corrected_sentence"] != sc["original_sentence"]:
                                st.markdown(
                                    render_inline_diff_html(
                                        str(sc["original_sentence"]),
                                        str(sc["suggested_corrected_sentence"]),
                                    ),
                                    unsafe_allow_html=True,
                                )
                        else:
                            st.warning("Requires human review — no safe automatic replacement.")
                    if sc.get("notes"):
                        st.caption(" · ".join(str(n) for n in sc["notes"][:2]))
                    for es in sc.get("evidence_sources") or []:
                        if es.get("quote"):
                            st.info(
                                f"Evidence ({es.get('source_title') or 'Source'}, p.{es.get('page') or 'N/A'}): \"{es.get('quote')}\""
                            )
        else:
            st.info("No sentence-level improvements generated for this manuscript.")

    with t_refs:
        st.markdown("#### Reference Review")
        if aggs:
            ref_lookup = {
                str(r.get("reference_id")): r
                for r in (result.get("references") or [])
                if r.get("reference_id") is not None
            }
            for agg in aggs:
                marker = agg.get("citation_marker") or "—"
                rids = [str(x) for x in (agg.get("reference_ids") or [])]
                r_title = next(((ref_lookup.get(rid) or {}).get("title") for rid in rids if (ref_lookup.get(rid) or {}).get("title")), "Untitled reference")
                raw_v = str(agg.get("citation_verdict") or agg.get("processing_status") or "NOT_EVALUATED")
                f_v = _FRIENDLY_VERDICT.get(raw_v, raw_v)
                ic = _VERDICT_ICONS.get(raw_v, "•")
                with st.expander(f"{ic} `{marker}` · **{f_v}** · {str(r_title)[:80]} ({agg.get('atomic_claim_count', 0)} claim(s))"):
                    st.write(f"**Reference:** {r_title}")
                    st.caption(
                        f"Claims: {agg.get('atomic_claim_count', 0)} · "
                        f"Completed: {agg.get('completed_claim_count', 0)} · "
                        f"Unavailable: {agg.get('unavailable_claim_count', 0)}"
                    )
                    rel_ids = set(agg.get("atomic_claim_ids") or [])
                    for rc in all_evaluated:
                        if rc.get("atomic_claim_id") in rel_ids:
                            st.write(f"- {rc.get('atomic_claim_text')} (**{_FRIENDLY_VERDICT.get(str(rc.get('final_verdict') or (rc.get('verification_pass_1') or {}).get('processing_status')), 'Pending')}**)")
        else:
            ref_count = len(result.get("references") or [])
            cite_count = len(result.get("citations") or [])
            if ref_count > 0 and cite_count == 0:
                st.info(
                    f"{ref_count} bibliography reference(s) were extracted, but no in-text citations could be mapped to them. "
                    "Check Citation Mapping in Advanced Details."
                )
            else:
                st.info("No references aggregated for this manuscript.")

    with t_dl:
        stem = Path(result.get("document", {}).get("original_filename", "manuscript")).stem
        st.write("Download a concise research review report (PDF recommended for reading and sharing).")
        dl_cols = st.columns(4)
        dl_cols[0].download_button(
            "PDF Report (Recommended)",
            data=render_pdf_report(result),
            file_name=f"{stem}_citeguard_report.pdf",
            mime="application/pdf",
            type="primary",
            key="dl_ver_pdf",
        )
        dl_cols[1].download_button(
            "HTML Report",
            data=render_html_report(result).encode("utf-8"),
            file_name=f"{stem}_citeguard_report.html",
            mime="text/html",
            key="dl_ver_html",
        )
        dl_cols[2].download_button(
            "Markdown Report",
            data=render_markdown_report(result).encode("utf-8"),
            file_name=f"{stem}_citeguard_report.md",
            mime="text/markdown",
            key="dl_ver_md",
        )
        dl_cols[3].download_button(
            "JSON Report",
            data=render_json_report(result),
            file_name=f"{stem}_citeguard_report.json",
            mime="application/json",
            key="dl_ver_json",
        )

    # Collapsed section for technical details, manual review, and excluded statements
    with st.expander("Advanced Details", expanded=False):
        used_llm_label = (
            f"{ver.get('llm_provider')} / {ver.get('llm_model')}"
            if ver.get("llm_actually_used") and ver.get("llm_provider")
            else "none (deterministic/offline)"
        )
        cfg_llm_label = (
            f"{ver.get('configured_llm_provider')} / {ver.get('configured_llm_model')}"
            if ver.get("configured_llm_provider")
            else "none"
        )
        st.caption(
            f"Decomposition: `{ver.get('decomposition_source')}` · "
            f"Retrieval: `{ver.get('retrieval_backend')}` · "
            f"NLI: `{ver.get('nli_backend')}` · "
            f"LLM used: `{used_llm_label}` · "
            f"Configured LLM: `{cfg_llm_label}` · "
            f"Limit: `{limit_val if limit_val is not None else 'Unlimited'}`"
        )
        if uncertain:
            st.markdown("**Statements Requiring Manual Review**")
            st.dataframe(
                [
                    {"Page": c.get("page_number"), "Statement": c.get("atomic_claim_text"), "Reason": c.get("classification_reason")}
                    for c in uncertain
                ],
                hide_index=True,
            )
        if excluded:
            st.markdown("**Excluded Non-Factual Statements**")
            st.dataframe(
                [
                    {"Page": c.get("page_number"), "Statement": c.get("atomic_claim_text"), "Reason": c.get("classification_reason")}
                    for c in excluded
                ],
                hide_index=True,
            )

        # Extraction & claim-processing diagnostics moved out of the normal results flow
        st.divider()
        st.markdown("**Extraction & Processing Diagnostics**")
        ext_pages = result.get("pages") or []
        ext_sents = result.get("sentences") or []
        ext_cites = result.get("citations") or []
        ext_refs = result.get("references") or []
        ext_mapped = sum(1 for ci in ext_cites if ci.get("mapping_status") == "mapped")
        st.caption(
            f"Pages: {result.get('document', {}).get('page_count', 0)} · "
            f"Extracted sentences: {len(ext_sents)} · "
            f"Citations detected: {len(ext_cites)} ({ext_mapped} mapped) · "
            f"References extracted: {len(ext_refs)} · "
            f"Unresolved citations: {len(result.get('unresolved_citations') or [])}"
        )
        if ext_pages:
            sel_pg = st.selectbox(
                "Inspect extracted text (PDF page)",
                [p["page_number"] for p in ext_pages],
                key="adv_extracted_page",
            )
            pg_obj = ext_pages[sel_pg - 1]
            st.text_area("Cleaned page text", pg_obj.get("cleaned_text", ""), height=220, disabled=True, key="adv_page_text")
        cite_sents = result.get("citation_bearing_sentences") or []
        if cite_sents:
            st.markdown("**Citation-Bearing Sentences**")
            st.dataframe(
                [
                    {"Page": s.get("page_number"), "Sentence": s.get("sentence"), "Citations": ", ".join(s.get("citation_ids") or [])}
                    for s in cite_sents
                ],
                hide_index=True,
            )
        mappings = result.get("citation_to_reference_mappings") or []
        if mappings:
            st.markdown("**Citation Mapping**")
            st.dataframe(
                [
                    {
                        "Citation": m.get("citation_marker"),
                        "Page": m.get("pdf_page_number"),
                        "Status": m.get("mapping_status"),
                        "Mapped IDs": ", ".join(str(x) for x in (m.get("mapped_reference_ids") or [])),
                        "Reason": m.get("mapping_reason") or "—",
                    }
                    for m in mappings
                ],
                hide_index=True,
            )
        proc_warnings = result.get("warnings") or []
        if proc_warnings:
            st.markdown("**Processing Warnings**")
            for pw in proc_warnings:
                st.caption(f"• {pw}")
        cp = result.get("claim_processing")
        if cp:
            st.markdown("**Claim Processing Diagnostics**")
            st.caption(
                f"Attempted: {cp.get('sentences_attempted', 0)} · "
                f"Analysed: {cp.get('sentences_successfully_analysed', 0)} · "
                f"Failed: {cp.get('sentences_failed', 0)} · "
                f"Atomic claims: {cp.get('atomic_claim_count', 0)}"
            )
            for cw in cp.get("processing_warnings") or []:
                st.caption(f"• {cw}")

    # Clearly separated, collapsed-by-default section for limit-deferred claims.
    with st.expander("Not Evaluated Claims", expanded=False):
        if deferred_claims:
            st.caption(
                f"**{len(deferred_claims)} deferred claim(s)** · "
                "Reason: Not evaluated because the configured maximum verification limit was reached."
            )
            st.dataframe(
                [
                    {
                        "Claim ID": c.get("atomic_claim_id"),
                        "Atomic Claim": c.get("atomic_claim_text"),
                        "Original Sentence": c.get("original_sentence"),
                        "Citation Markers": ", ".join(c.get("attributed_citation_markers") or []) or "None",
                        "Reference IDs": ", ".join(c.get("attributed_reference_ids") or []) or "None",
                        "Attribution Status": c.get("attribution_status"),
                        "Reason": "Not evaluated because the configured maximum verification limit was reached.",
                    }
                    for c in deferred_claims
                ],
                hide_index=True,
            )
        else:
            st.info("All eligible factual claims were evaluated.")


_UI_PROVIDER_OPTIONS = ["groq", "google", "openrouter", "openai-compatible", "openai", "none"]


def _api_key_for_provider(provider_name: str) -> str:
    """Look up the configured API key for a specific provider without exposing it."""
    p = (provider_name or "").strip().lower()
    if p == "none":
        return ""
    if p == "google":
        return (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("CITEGUARD_LLM_API_KEY")
            or ""
        )
    if p == "groq":
        return os.getenv("GROQ_API_KEY") or os.getenv("CITEGUARD_LLM_API_KEY") or ""
    if p == "openrouter":
        return os.getenv("OPENROUTER_API_KEY") or os.getenv("CITEGUARD_LLM_API_KEY") or ""
    if p == "openai":
        return os.getenv("OPENAI_API_KEY") or os.getenv("CITEGUARD_LLM_API_KEY") or ""
    return (
        os.getenv("CITEGUARD_LLM_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    )


def LLM_PROVIDER_FROM_ENV() -> str:
    return (os.getenv("CITEGUARD_LLM_PROVIDER", "none").strip().lower() or "none")


def LLM_MODEL_FROM_ENV(provider_name: str | None = None) -> str:
    p = (provider_name or LLM_PROVIDER_FROM_ENV()).strip().lower()
    defaults = PROVIDER_DEFAULTS.get(p)
    if defaults:
        env_model = os.getenv(defaults["model_env"], "").strip()
        if env_model:
            return env_model
        if p == LLM_PROVIDER_FROM_ENV():
            primary_env = os.getenv("CITEGUARD_LLM_MODEL", "").strip()
            if primary_env:
                return primary_env
        return defaults["model"]
    return os.getenv("CITEGUARD_LLM_MODEL", "openai/gpt-oss-20b")


def LLM_BASE_URL_FROM_ENV(provider_name: str | None = None) -> str:
    p = (provider_name or LLM_PROVIDER_FROM_ENV()).strip().lower()
    if p == LLM_PROVIDER_FROM_ENV():
        primary_url = os.getenv("CITEGUARD_LLM_BASE_URL", "").strip()
        if primary_url:
            return primary_url.rstrip("/")
    defaults = PROVIDER_DEFAULTS.get(p)
    if defaults:
        return defaults["base_url"].rstrip("/")
    return os.getenv("CITEGUARD_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def LLM_BATCH_SIZE_FROM_ENV() -> int:
    try:
        return max(1, int(os.getenv("CITEGUARD_LLM_BATCH_SIZE", "10")))
    except ValueError:
        return 10


def LLM_API_KEY_FROM_ENV() -> str:
    return _api_key_for_provider(LLM_PROVIDER_FROM_ENV())


def _active_storage_namespace() -> str:
    """Return 'local' for single-user runs, or an isolated per-session ID in multi-user mode."""
    if os.getenv("CITEGUARD_MULTI_USER", "0") == "1":
        if "citeguard_storage_namespace" not in st.session_state:
            import uuid
            st.session_state["citeguard_storage_namespace"] = f"session_{uuid.uuid4().hex[:16]}"
        return sanitize_namespace(st.session_state["citeguard_storage_namespace"])
    return sanitize_namespace(os.getenv("CITEGUARD_STORAGE_NAMESPACE", "local"))


def _saved_results(namespace: str | None = None) -> list[dict[str, Any]]:
    ns = sanitize_namespace(namespace or _active_storage_namespace())
    retained = list_retained_papers(PROCESSED_DIR, namespace=ns)
    saved: list[dict[str, Any]] = []
    if retained:
        for entry in retained:
            p_str = entry.get("processed_json_path")
            if not p_str:
                continue
            path = Path(p_str)
            if not path.is_file() or not can_access_result_path(path, PROCESSED_DIR, namespace=ns):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict):
                data = migrate_legacy_result(data, path, UPLOADS_DIR)
                saved.append({"path": path, "data": data})
        return saved

    # Fallback ONLY when no retention manifest exists yet in single-user local mode
    # (preserves loading legacy manually-placed processed JSONs).
    if os.getenv("CITEGUARD_MULTI_USER", "0") == "1":
        return []
    for path in sorted(
        PROCESSED_DIR.glob("*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict):
            data = migrate_legacy_result(data, path, UPLOADS_DIR)
            saved.append({"path": path, "data": data})
    return saved


def _find_saved_result(source_hash: str) -> dict[str, Any] | None:
    for item in _saved_results():
        data = item["data"]
        if data.get("source_sha256") == source_hash:
            data["output_json_path"] = str(item["path"])
            return data
    return None


def main() -> None:
    """Render modern SaaS CiteGuard dashboard, sidebar navigation, and results."""
    st.set_page_config(page_title=f"{APP_NAME} — Make Every Scientific Claim Trustworthy", layout="wide")

    saved_results = _saved_results()
    with st.sidebar:
        st.markdown(
            f'<div class="cg-brand">'
            f'<div class="cg-brand-icon">{CITEGUARD_LOGO_SVG}</div>'
            f'<div><div class="cg-brand-title">CiteGuard</div>'
            f'<div class="cg-brand-sub">Scientific Evidence Workspace</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if saved_results:
            sd = saved_results[0]["data"].get("document", {})
            sv = "Verified" if saved_results[0]["data"].get("verification") else "Extracted"
            st.markdown(
                f'<div class="cg-side-card">'
                f'<strong>Active Paper</strong><br>'
                f'{sd.get("original_filename", "Unknown")}<br>'
                f'<span style="opacity:0.75;">{sd.get("page_count", "?")} pages · {sv}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="cg-side-card">'
                '<strong>Active Paper</strong><br>'
                '<span style="opacity:0.75;">No paper loaded yet</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            "**Workspace**\n"
            "- Overview\n"
            "- Fix First\n"
            "- All Claims\n"
            "- Missing Citations\n"
            "- Suggested Improvements\n"
            "- References\n"
            "- Download Report"
        )
        st.divider()
        st.markdown("**Appearance**")
        dark_mode = st.toggle("Dark mode", value=False, key="cg_dark_mode")
        st.caption("Local & free-tier friendly · API keys never exposed.")

    st.markdown(build_theme_css(dark=dark_mode), unsafe_allow_html=True)
    st.markdown(
        f'<div class="cg-workspace-header">'
        f'<div class="cg-workspace-kicker">Scientific Evidence Workspace</div>'
        f'<h1 class="cg-workspace-title">{CITEGUARD_LOGO_SVG} CiteGuard</h1>'
        f'<p class="cg-workspace-sub">Inspect the evidential reliability of your research paper — '
        f'connect each factual claim to its cited source, compare scientific details, and review safe improvements.</p>'
        f'</div>'
        + render_workflow_strip_html(),
        unsafe_allow_html=True,
    )

    if saved_results:
        current_saved = saved_results[0]
        saved_doc = current_saved["data"].get("document", {})
        saved_name = saved_doc.get("original_filename", current_saved["path"].name)
        saved_ver = current_saved["data"].get("verification") or {}
        saved_sum = saved_ver.get("summary") or {}
        saved_cp = current_saved["data"].get("claim_processing") or {}
        is_interrupted = bool(
            saved_cp.get("partial_processing")
            or saved_sum.get("deferred_claims", 0) > 0
            or saved_sum.get("processing_failures", 0) > 0
        )
        with st.expander("Current Stored Research Paper"):
            status_tag = "Partial / Interrupted" if is_interrupted else "Completed"
            st.write(f"**Stored paper:** {saved_name} · {saved_doc.get('page_count', '?')} pages · Status: **{status_tag}**")
            if is_interrupted:
                st.info(
                    "This paper has incomplete or interrupted analysis. Upload the same PDF and click "
                    "**Process Manuscript** to continue from saved checkpoints without repeating completed work."
                )
            if st.button("Load current paper results", icon=":material/description:", key="load_current_saved"):
                loaded = current_saved["data"]
                loaded["output_json_path"] = str(current_saved["path"])
                st.session_state["processed_result"] = loaded
                st.session_state["loaded_saved_result"] = True
                st.success("Loaded the currently stored research paper.")

    uploaded_file = st.file_uploader(
        "Upload one scientific manuscript (PDF · max 50 MB)",
        type=["pdf"],
        accept_multiple_files=False,
        key="manuscript_upload",
    )
    if uploaded_file is not None:
        st.caption(
            f"Selected: {uploaded_file.name} · "
            f"{uploaded_file.size:,} bytes ({uploaded_file.size / 1024:.1f} KB)"
        )

    with st.expander("Advanced Settings", expanded=False):
        config_mode_choice = st.radio(
            "Configuration mode",
            ["Automatic", "Manual"],
            index=0,
            horizontal=True,
            key="cg_config_mode",
            help="Automatic selects safe defaults. Manual lets researchers override individual settings for controlled experiments.",
        )
        is_manual = config_mode_choice == "Manual"

        env_provider = LLM_PROVIDER_FROM_ENV()
        default_idx = (
            _UI_PROVIDER_OPTIONS.index(env_provider)
            if env_provider in _UI_PROVIDER_OPTIONS
            else _UI_PROVIDER_OPTIONS.index("none")
        )
        env_stack = ProviderStackConfig.from_environment()
        provider = st.selectbox(
            "LLM provider",
            _UI_PROVIDER_OPTIONS,
            index=default_idx,
            key="llm_provider_select",
        )
        model = st.text_input(
            "Model",
            value=LLM_MODEL_FROM_ENV(provider),
            key=f"llm_model_{provider}",
            disabled=(provider == "none"),
        )
        if provider == "openai-compatible":
            base_url = st.text_input(
                "OpenAI-compatible base URL",
                value=LLM_BASE_URL_FROM_ENV(provider),
                key="llm_base_url_custom",
            )
        else:
            base_url = LLM_BASE_URL_FROM_ENV(provider)
            if provider != "none":
                st.caption(f"Endpoint: `{base_url}`")

        selected_api_key = _api_key_for_provider(provider)
        fallback_names = [f"{fb.provider} ({fb.model})" for fb in env_stack.fallbacks]
        if provider == "none":
            st.info("Offline mode active: no external LLM API calls will be made.")
        else:
            key_status = "configured (hidden)" if selected_api_key else "NOT configured"
            defaults = PROVIDER_DEFAULTS.get(provider, {})
            key_var = defaults.get("key_env", "CITEGUARD_LLM_API_KEY")
            st.caption(
                f"API key (`{key_var}`): **{key_status}** · "
                f"Configured free-tier fallbacks: {', '.join(fallback_names) if fallback_names else 'None'}"
            )
            if not selected_api_key:
                st.warning(
                    f"No API key found for `{provider}`. Add `{key_var}` to your local `.env` "
                    "file, or keep provider set to `none` for offline mode."
                )

        st.divider()
        st.markdown("**Verification & Retrieval Options**")
        # Automatic mode ALWAYS runs end-to-end verification by default.
        # Manual mode lets researchers toggle it ON/OFF (e.g. preparation-only runs).
        manual_llm_mode = "auto"
        selected_batch_size = min(MAX_BATCH_SIZE, max(MIN_BATCH_SIZE, LLM_BATCH_SIZE_FROM_ENV()))
        pilot_processing = False
        allow_direct_url = False
        if is_manual:
            run_verification = st.toggle(
                "Run end-to-end verification pipeline",
                value=True,
                key="manual_run_verification",
                help="Turn OFF to run extraction and claim preparation only (not a verified paper).",
            )
            if not run_verification:
                st.info(
                    "Preparation-only mode: end-to-end verification will NOT run. "
                    "Results will not be presented as a verified research paper."
                )
            manual_llm_mode = st.selectbox(
                "LLM claim processing mode",
                ["auto", "enabled", "offline"],
                index=0,
                key="manual_llm_mode",
            )
            selected_batch_size = int(
                st.number_input(
                    "Batch size (1–30)",
                    min_value=MIN_BATCH_SIZE,
                    max_value=MAX_BATCH_SIZE,
                    value=selected_batch_size or DEFAULT_BATCH_SIZE,
                    step=1,
                    key="manual_batch_size",
                    help="Controls request size and throughput; does not by itself improve scientific accuracy.",
                )
            )
            pilot_processing = st.toggle(
                "Pilot test (process first 20 sentences only)",
                value=False,
                key="manual_pilot_mode",
                help="Marks results as partial/pilot — not a complete paper verification.",
            )
            allow_online_lookup = st.toggle(
                "Allow online scholarly search",
                value=False,
                key="manual_online_search",
                help="Queries free official APIs (OpenAlex, arXiv, Semantic Scholar, PubMed, Europe PMC).",
            )
            allow_direct_url = st.toggle(
                "Allow direct URL retrieval",
                value=False,
                key="manual_direct_url",
                help="Fetches supported HTTP/HTTPS research URLs embedded in references.",
            )
            enable_dual_verification = st.toggle(
                "Enable selective dual verification for disputed cited claims",
                value=True,
                key="manual_dual_ver",
            )
        else:
            run_verification = True
            allow_online_lookup = st.toggle(
                "Allow online scholarly search & direct URL retrieval",
                value=False,
                help="Fetches direct HTTP/HTTPS reference URLs and queries free official APIs (OpenAlex, arXiv, Semantic Scholar, PubMed, Europe PMC). No API keys required.",
            )
            allow_direct_url = allow_online_lookup
            enable_dual_verification = st.toggle(
                "Enable selective dual verification for disputed cited claims",
                value=True,
            )

        nli_opt = os.getenv("CITEGUARD_NLI_ENABLED", "0") == "1"
        dense_opt = os.getenv("CITEGUARD_DENSE_RETRIEVAL", "0") == "1"
        nli_backend_name = "neural_nli" if nli_opt else "lexical_heuristic_nli"
        ret_backend_name = "dense_faiss" if dense_opt else "bm25_tfidf"

        proc_cfg = resolve_processing_config(
            config_mode="manual" if is_manual else "automatic",
            llm_mode=manual_llm_mode,
            provider=provider,
            model=model.strip() or LLM_MODEL_FROM_ENV(provider),
            has_api_key=bool(selected_api_key),
            batch_size=selected_batch_size,
            pilot_mode=pilot_processing,
            run_verification=run_verification,
            allow_online_search=allow_online_lookup,
            allow_direct_url=allow_direct_url,
            enable_dual_verification=enable_dual_verification,
            nli_backend=nli_backend_name,
            retrieval_backend=ret_backend_name,
        )
        eff_cfg = proc_cfg["effective"]
        batch_size = eff_cfg["batch_size"]
        run_claim_processing = bool(eff_cfg["llm_claim_processing_enabled"])
        resume_incomplete_processing = True

        for cfg_warn in proc_cfg["warnings"]:
            st.warning(cfg_warn)

        if eff_cfg["analysis_mode_label"] != "Offline deterministic":
            st.caption(
                f"Processing mode: **{eff_cfg['analysis_mode_label']}** (`{provider}` / `{model}`) with offline fallback · "
                f"Batch size: `{batch_size}` · {'Pilot (20 sentences)' if eff_cfg['pilot_mode'] else 'Full paper'} · Auto-checkpoint enabled"
            )
        else:
            st.caption(
                "Processing mode: **Automatic offline deterministic** (no external API calls) · "
                f"{'Pilot (20 sentences)' if eff_cfg['pilot_mode'] else 'Full paper'} · Auto-checkpoint enabled"
            )
        st.caption(
            f"Optional backends — Neural NLI: `{'enabled' if nli_opt else 'disabled (default: lexical_heuristic_nli)'}` · "
            f"Dense retrieval (Sentence-Transformers/FAISS): `{'enabled' if dense_opt else 'disabled (default: bm25_tfidf)'}`"
        )

    process_clicked = st.button(
        "Process Manuscript",
        type="primary",
        disabled=uploaded_file is None,
        icon=":material/description:",
    )
    if process_clicked and uploaded_file is not None:
        progress_bar = st.progress(0, text="1/4 Reading your research paper...")
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        try:
            pdf_bytes = uploaded_file.getvalue()
            source_hash = hashlib.sha256(pdf_bytes).hexdigest()
            t0 = time.perf_counter()
            result = process_manuscript(pdf_bytes, uploaded_file.name)
            timings["pdf_and_citations_s"] = round(time.perf_counter() - t0, 2)
            progress_bar.progress(20, text="2/4 Identifying factual claims and citations...")
            # Build ONE shared ProviderManager for both Stage 3A and Verification
            # so provider selection, model, API keys, and free-tier fallback stay consistent.
            active_llm_manager = None
            selected_key = _api_key_for_provider(provider) or None
            if (run_claim_processing or run_verification) and provider != "none":
                override = ProviderConfig(
                    provider=provider,
                    model=model.strip() or LLM_MODEL_FROM_ENV(provider),
                    api_key=selected_key,
                    base_url=base_url.rstrip("/") or LLM_BASE_URL_FROM_ENV(provider),
                )
                candidate_mgr = create_provider_manager(
                    primary_override=override,
                    cache_dir=CACHE_DIR,
                )
                if candidate_mgr.has_configured_provider():
                    candidate_mgr.current_source_sha256 = source_hash
                    active_llm_manager = candidate_mgr

            if run_claim_processing:
                llm_config = LLMConfig(
                    provider=provider,
                    model=model.strip() or LLM_MODEL_FROM_ENV(provider),
                    api_key=selected_key,
                    base_url=base_url.rstrip("/") or LLM_BASE_URL_FROM_ENV(provider),
                )
                pilot_limit = 20 if pilot_processing else None
                existing_result = _find_saved_result(source_hash)
                if (
                    existing_result is not None
                    and existing_result.get("claim_processing") is not None
                ):
                    result["claim_processing"] = existing_result["claim_processing"]
                    result["source_sha256"] = source_hash
                    logger.info(
                        "Reused persisted Stage 3A output for duplicate PDF hash."
                    )
                    claim_data = result["claim_processing"]
                else:
                    existing_result = None
                    claim_data = None
                
                active_key = configuration_key(
                    source_hash,
                    llm_config.provider,
                    llm_config.model,
                    llm_config.base_url,
                    int(batch_size),
                    pilot_limit,
                    METADATA_FILTER_VERSION,
                )
                if claim_data is not None:
                    pass
                elif (
                    st.session_state.get("claim_processing_active_key") == active_key
                    and st.session_state.get("claim_processing_result")
                ):
                    claim_data = st.session_state["claim_processing_result"]
                else:
                    stage3a_client = active_llm_manager or create_llm_client(llm_config)
                    claim_data = process_claims(
                        result,
                        stage3a_client,
                        batch_size=int(batch_size),
                        sentence_limit=pilot_limit,
                        source_sha256=source_hash,
                        checkpoint_directory=(
                            CHECKPOINT_DIR if resume_incomplete_processing else None
                        ),
                    )
                    st.session_state["claim_processing_active_key"] = active_key
                    st.session_state["claim_processing_result"] = claim_data
                result["claim_processing"] = claim_data
                logger.info(
                    "Completed Stage 3A claim processing: %d atomic claims",
                    claim_data["atomic_claim_count"],
                )
            if run_verification:
                existing_for_ver = _find_saved_result(source_hash)
                prior_ver = (
                    existing_for_ver.get("verification")
                    if isinstance(existing_for_ver, dict)
                    else None
                )

                def _on_progress(done: int, total: int, _label: str) -> None:
                    frac = (done / total) if total > 0 else 1.0
                    pct = min(90, 25 + int(frac * 65))
                    progress_bar.progress(
                        pct,
                        text=f"3/4 Checking claims against research evidence ({done} of {total})...",
                    )

                t_ver = time.perf_counter()
                result["verification"] = run_verification_pipeline(
                    result,
                    llm=active_llm_manager,
                    local_pdf_dir=REFERENCE_PDFS_DIR,
                    cache_dir=CACHE_DIR,
                    allow_online_lookup=eff_cfg["allow_online_search"],
                    allow_direct_url=eff_cfg["allow_direct_url"],
                    enable_dual_verification=eff_cfg["enable_dual_verification"],
                    max_claims_to_verify=None,
                    previous_verification=prior_ver,
                    configuration_meta=proc_cfg,
                    progress_callback=_on_progress,
                )
                timings["verification_s"] = round(time.perf_counter() - t_ver, 2)
            result["configuration"] = proc_cfg
            timings["total_s"] = round(time.perf_counter() - t_start, 2)
            result["performance_timings"] = timings
            progress_bar.progress(95, text="4/4 Preparing suggestions for improvement...")
            saved_pdf_path = save_uploaded_pdf(pdf_bytes, uploaded_file.name, UPLOADS_DIR)
            result["document"]["stored_filename"] = saved_pdf_path.name
            result["document"]["stored_path"] = str(saved_pdf_path)
            result["source_sha256"] = source_hash
            output_path = save_processed_json(result, uploaded_file.name, PROCESSED_DIR)
            result["output_json_path"] = str(output_path)

            # Apply automatic single-paper retention ONLY AFTER new files are safely saved.
            active_ns = _active_storage_namespace()
            doc_info = result.get("document") or {}
            ver_status = "completed" if result.get("verification") else "not_run"
            retention_report = register_paper_and_prune(
                namespace=active_ns,
                source_sha256=source_hash,
                original_filename=uploaded_file.name,
                stored_pdf_path=saved_pdf_path,
                processed_json_path=output_path,
                uploads_dir=UPLOADS_DIR,
                processed_dir=PROCESSED_DIR,
                checkpoint_dir=CHECKPOINT_DIR,
                cache_dir=CACHE_DIR,
                paper_id=doc_info.get("document_id") or source_hash[:12],
                page_count=doc_info.get("page_count"),
                processing_status="completed",
                verification_status=ver_status,
                max_papers=DEFAULT_MAX_PAPERS,
            )
            if retention_report.get("cleanup_errors"):
                st.warning(
                    "Old paper data may still remain because cleanup encountered an error. "
                    "CiteGuard will retry cleanup on the next upload."
                )
                for err_msg in retention_report["cleanup_errors"]:
                    st.warning(f"Storage cleanup warning: {err_msg}")

            progress_bar.progress(100, text="Analysis complete.")
            st.session_state["processed_result"] = result
            logger.info("Saved uploaded manuscript and result JSON: %s", output_path)
            if retention_report.get("evicted_papers"):
                st.success(
                    "New research paper uploaded successfully. "
                    "Previous research paper data has been replaced."
                )
            else:
                st.success("Manuscript processing completed.")
        except PDFProcessingError as error:
            logger.info("Manuscript upload rejected: %s", error)
            st.error(str(error))
        except OSError:
            logger.exception("Could not save uploaded manuscript processing output.")
            st.error(
                "The PDF was processed, but its local files could not be saved. "
                "Check the data folder permissions and available disk space."
            )

    result = st.session_state.get("processed_result")
    if result is not None and uploaded_file is not None:
        current_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        saved_hash = result.get("source_sha256")
        if saved_hash is not None and current_hash == saved_hash:
            _show_results(result)
        else:
            st.info("Process the newly selected PDF to view its results.")
    elif result is not None and uploaded_file is None:
        if st.session_state.get("loaded_saved_result"):
            _show_results(result)
        else:
            st.info("Upload the processed manuscript again to view its results.")

    st.divider()
    with st.expander("Storage, Health Check & Evaluation Tools (Advanced)", expanded=False):
        active_ns = _active_storage_namespace()
        st_summary = get_storage_summary(
            PROCESSED_DIR,
            namespace=active_ns,
            cache_dir=CACHE_DIR,
            max_papers=DEFAULT_MAX_PAPERS,
        )
        cur = st_summary.get("current_paper")
        cache_info = st_summary.get("cache") or {}
        last_clean = st_summary.get("last_cache_cleanup") or {}
        st.caption(
            f"Retained papers: **{st_summary['retained_count']} / {st_summary['max_papers']} maximum** · "
            f"Namespace: `{st_summary['namespace']}`"
        )
        if cur:
            st.write(f"**Current paper filename:** {cur['original_filename']}")
            st.write(f"**Paper ID:** `{cur['paper_id']}`")
            st.write(f"**Upload date and time (UTC):** {cur.get('uploaded_at') or 'Unknown'}")
            st.write(f"**Processing status:** {cur.get('processing_status', 'completed')}")
            st.write(f"**Verification status:** {cur.get('verification_status', 'not_run')}")
            st.write(
                f"**Number of pages:** {cur['page_count'] if cur.get('page_count') is not None else 'Unknown'}"
            )
            st.write(
                f"**Current paper storage:** {cur['kb']:.1f} KB ({cur['mb']:.2f} MB) "
                f"across {cur.get('file_count', 0)} file(s)"
            )
        else:
            st.info("No research paper is currently stored. Upload a research paper to begin.")

        st.divider()
        st.write("**Cache Storage Breakdown**")
        paper_cache_kb = cache_info.get("paper_cache_bytes", 0) / 1024
        shared_bytes = cache_info.get("shared_scholarly_bytes", 0) + cache_info.get("shared_quota_bytes", 0)
        shared_files = cache_info.get("shared_scholarly_files", 0) + cache_info.get("shared_quota_files", 0)
        legacy_kb = cache_info.get("legacy_untagged_llm_bytes", 0) / 1024
        st.write(
            f"- **Paper-specific LLM cache:** {cache_info.get('paper_cache_files', 0)} file(s) "
            f"({paper_cache_kb:.1f} KB)"
        )
        st.write(
            f"- **Shared cache (scholarly metadata + quota):** {shared_files} file(s) "
            f"({shared_bytes / 1024:.1f} KB)"
        )
        if cache_info.get("legacy_untagged_llm_files", 0) > 0:
            st.write(
                f"- **Legacy untagged LLM cache (preserved, uncertain ownership):** "
                f"{cache_info['legacy_untagged_llm_files']} file(s) ({legacy_kb:.1f} KB)"
            )
        st.write(
            f"- **Total cache:** {cache_info.get('total_cache_files', 0)} file(s) "
            f"({cache_info.get('total_cache_mb', 0.0):.2f} MB)"
        )
        if last_clean:
            st.caption(
                f"Last cleanup — expired: {last_clean.get('expired_count', 0)}, "
                f"evicted (cap): {last_clean.get('evicted_count', 0)}, "
                f"temp removed: {last_clean.get('temp_removed_count', 0)}, "
                f"total deleted: {last_clean.get('total_deleted_count', 0)}"
            )
        if st_summary.get("pending_cleanup_count", 0) > 0:
            st.warning(
                f"{st_summary['pending_cleanup_count']} old file(s) are pending cleanup "
                "and will be retried on the next upload."
            )

        st.divider()
        st.write("**Provider Health Check & Synthetic Pilot Benchmarks**")
        if st.button("Check configured providers", key="provider_health_check"):
            mgr = create_provider_manager(cache_dir=CACHE_DIR)
            st.json(mgr.health_check())
        if st.button("Run synthetic pilot benchmarks", key="run_synthetic_bench"):
            cc_path = BENCHMARKS_DIR / "claim_classification_pilot.json"
            mm_path = BENCHMARKS_DIR / "mismatch_benchmark_pilot.json"
            if cc_path.is_file() and mm_path.is_file():
                cc_eval = evaluate_claim_classification(cc_path)
                mm_eval = evaluate_mismatch_benchmark(mm_path)
                st.warning(
                    "Results below are on SYNTHETIC pilot datasets (NOT real manuscript evaluation data)."
                )
                st.write("**Claim classification pilot (30 synthetic statements)**")
                st.json(cc_eval["metrics"])
                st.write("**Fine-grained mismatch pilot (36 synthetic pairs)**")
                st.dataframe(
                    [
                        {
                            "System": name,
                            "Verdict Accuracy": stats["verdict_metrics"]["accuracy"],
                            "Macro-F1": stats["verdict_metrics"]["macro_f1"],
                            "Mismatch P": stats["mismatch_metrics"]["precision"],
                            "Mismatch R": stats["mismatch_metrics"]["recall"],
                            "Mismatch F1": stats["mismatch_metrics"]["f1"],
                            "Category Acc": stats["mismatch_metrics"]["category_accuracy"],
                            "FPR": stats["mismatch_metrics"]["false_positive_rate"],
                        }
                        for name, stats in mm_eval["systems"].items()
                    ],
                    hide_index=True,
                )
            else:
                st.error("Benchmark files not found under data/benchmarks/.")

    st.divider()
    st.subheader("Pipeline status")
    st.write(
        "- **Implemented:** local PDF validation, section-aware text and "
        "publication-metadata segmentation, reference parsing, rule-based "
        "citation extraction, reference mapping, free-tier multi-provider "
        "LLM fallback (Groq / Google Gemini / OpenRouter), Stage 3A claim "
        "identification and decomposition, Stage 3B atomic classification & "
        "claim–citation attribution, word-boundary BM25+TF-IDF evidence retrieval, "
        "direct HTTP/HTTPS reference URL retrieval, 5-source scholarly API "
        "adapters, 11-category scientific attribute alignment, selective dual "
        "verification, citation-level aggregation, evidence-grounded "
        "sentence-level corrections, synthetic pilot benchmarks, "
        "and downloadable JSON/Markdown/HTML/PDF reports."
    )
    st.write(
        "- **Optional / Experimental:** neural NLI (`CITEGUARD_NLI_ENABLED=1`) "
        "and dense Sentence-Transformers/FAISS retrieval (`CITEGUARD_DENSE_RETRIEVAL=1`) "
        "are disabled by default for 4 GB RAM compatibility."
    )
    st.caption(
        "CiteGuard is an evidence-auditing framework. It evaluates alignment with "
        "retrieved evidence and does not establish absolute scientific truth."
    )


if __name__ == "__main__":
    main()
