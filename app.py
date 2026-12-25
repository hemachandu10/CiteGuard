"""Streamlit interface for CiteGuard's Stage 2 PDF processing workflow."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import streamlit as st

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
    """Render the computed manuscript summary and its five result views."""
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

    json_path = result["output_json_path"]
    st.download_button(
        "Download structured JSON",
        data=Path(json_path).read_bytes(),
        file_name=Path(json_path).name,
        mime="application/json",
        icon=":material/download:",
    )
    st.caption(f"JSON saved locally to {json_path}")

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
    limit_label = str(limit_val) if limit_val is not None else "Unlimited"

    # Progress and limit indicator
    st.info(
        f"**Verification progress:** {evaluated_count} of {eligible_count} eligible claims evaluated "
        f"(configured maximum limit: `{limit_label}`)."
    )
    if deferred_count > 0:
        st.warning(
            f"{deferred_count} eligible claim(s) were not evaluated because the configured "
            f"maximum verification limit ({limit_label}) was reached. "
            "Only the evaluated subset is reflected in the verdict counts below."
        )

    row0 = st.columns(4)
    row0[0].metric("Eligible factual claims", eligible_count)
    row0[1].metric("Max verification limit", limit_label)
    row0[2].metric("Evaluated claims", evaluated_count)
    row0[3].metric("Deferred (not evaluated)", deferred_count)

    row1 = st.columns(4)
    row1[0].metric("Extracted sentences", summary.get("total_extracted_sentences", 0))
    row1[1].metric("Cited factual claims", summary.get("cited_factual_claims", 0))
    row1[2].metric("Uncited factual claims", summary.get("uncited_factual_claims", 0))
    row1[3].metric("Excluded non-factual", summary.get("excluded_non_factual_statements", 0))

    row2 = st.columns(4)
    row2[0].metric("Supported", summary.get("supported_claims", 0))
    row2[1].metric("Contradicted", summary.get("contradicted_claims", 0))
    row2[2].metric("Insufficient evidence", summary.get("insufficient_evidence_claims", 0))
    row2[3].metric("Partially supported cites", summary.get("partially_supported_citations", 0))

    row3 = st.columns(4)
    row3[0].metric("Conflicting verification", summary.get("conflicting_verification_claims", 0))
    row3[1].metric("Unavailable sources", summary.get("unavailable_sources", 0))
    row3[2].metric("Processing failures", summary.get("processing_failures", 0))
    row3[3].metric("Uncertain classification", summary.get("classification_uncertain_statements", 0))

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
        "Note: CiteGuard is an evidence-auditing framework, not an absolute truth engine."
    )

    st.markdown("### Evaluated Claims")
    v_cited, v_uncited, v_corr, v_excl, v_agg, v_dl = st.tabs(
        [
            f"Cited Factual ({len(cited)})",
            f"Uncited Factual ({len(uncited)})",
            f"Sentence Corrections ({len(sentence_corrections)})",
            f"Excluded Non-Factual ({len(excluded)})",
            f"Citation Aggregation ({len(aggs)})",
            "Download Reports",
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
            st.markdown(f"**Verdict:** {icon} {friendly_status}")
            # 4. Key evidence (one concise quote with source)
            if p1.get("evidence_quote"):
                short_quote = str(p1["evidence_quote"]).strip()
                if len(short_quote) > 360:
                    short_quote = short_quote[:357] + "..."
                src_label = f" ({source_title})" if source_title else ""
                st.info(f"**Key evidence{src_label}:** \"{short_quote}\"")
            elif raw_status == "SOURCE_UNAVAILABLE":
                st.caption("**Key evidence:** Cited or scholarly source could not be accessed.")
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

    with v_cited:
        if cited:
            for c in cited:
                _render_claim_card(c)
        else:
            st.info("No evaluated cited factual claims.")

    with v_uncited:
        if uncited:
            for c in uncited:
                _render_claim_card(c)
        else:
            st.info("No evaluated uncited factual claims.")

    with v_corr:
        if sentence_corrections:
            st.caption(
                "Suggested corrections are derived strictly from retrieved evidence and do not modify the uploaded manuscript. "
                "Always review before editing."
            )
            for sc in sentence_corrections:
                status = sc.get("correction_status") or "NO_CORRECTION_AVAILABLE"
                sc_icon = _VERDICT_ICONS.get(str(status), "•")
                with st.expander(f"{sc_icon} `{sc.get('original_sentence_id')}` (p.{sc.get('page_number')}) · **{status}** · {str(sc.get('original_sentence', ''))[:80]}"):
                    col_orig, col_corr = st.columns(2)
                    with col_orig:
                        st.markdown("**Original sentence**")
                        st.write(sc.get("original_sentence"))
                    with col_corr:
                        st.markdown("**Suggested corrected sentence**")
                        if sc.get("suggested_corrected_sentence"):
                            st.success(sc["suggested_corrected_sentence"])
                        else:
                            st.warning("No automated replacement available — manual review required.")
                    st.caption(
                        f"Status: `{status}` · Method: `{sc.get('correction_method')}` · "
                        f"Citations: {', '.join(sc.get('citation_markers') or []) or 'None'} · "
                        f"Mismatches: {', '.join(sc.get('mismatch_categories') or []) or 'None'}"
                    )
                    if sc.get("atomic_claims"):
                        st.markdown("**Atomic claims & verdicts**")
                        st.dataframe(
                            [
                                {
                                    "ID": ac.get("atomic_claim_id"),
                                    "Claim": ac.get("atomic_claim_text"),
                                    "Verdict": ac.get("verdict") or ac.get("processing_status"),
                                    "Mismatches": ", ".join(ac.get("mismatch_categories") or []) or "—",
                                    "Attribution": ac.get("attribution_status"),
                                }
                                for ac in sc["atomic_claims"]
                            ],
                            hide_index=True,
                        )
                    for es in sc.get("evidence_sources") or []:
                        if es.get("quote"):
                            st.info(
                                f"Evidence ({es.get('source_title') or 'Source'}, p.{es.get('page') or 'N/A'}): \"{es.get('quote')}\""
                            )
                    for note in sc.get("notes") or []:
                        st.caption(f"• {note}")
        else:
            st.info("No sentence-level corrections generated for this manuscript.")

    with v_excl:
        if excluded:
            st.dataframe(
                [
                    {
                        "ID": c.get("atomic_claim_id"),
                        "Page": c.get("page_number"),
                        "Statement": c.get("atomic_claim_text"),
                        "Reason": c.get("classification_reason"),
                    }
                    for c in excluded
                ],
                hide_index=True,
            )
        else:
            st.info("No non-factual statements were excluded.")
        if uncertain:
            st.markdown("**Uncertain classifications retained for review**")
            st.dataframe(
                [
                    {
                        "ID": c.get("atomic_claim_id"),
                        "Page": c.get("page_number"),
                        "Statement": c.get("atomic_claim_text"),
                        "Reason": c.get("classification_reason"),
                    }
                    for c in uncertain
                ],
                hide_index=True,
            )

    with v_agg:
        if aggs:
            st.dataframe(aggs, hide_index=True)
        else:
            st.info("No citation-level aggregations available.")

    with v_dl:
        stem = Path(result.get("document", {}).get("original_filename", "manuscript")).stem
        dl_cols = st.columns(4)
        dl_cols[0].download_button(
            "JSON Report",
            data=render_json_report(result),
            file_name=f"{stem}_citeguard_report.json",
            mime="application/json",
            key="dl_ver_json",
        )
        dl_cols[1].download_button(
            "Markdown Report",
            data=render_markdown_report(result).encode("utf-8"),
            file_name=f"{stem}_citeguard_report.md",
            mime="text/markdown",
            key="dl_ver_md",
        )
        dl_cols[2].download_button(
            "HTML Report",
            data=render_html_report(result).encode("utf-8"),
            file_name=f"{stem}_citeguard_report.html",
            mime="text/html",
            key="dl_ver_html",
        )
        dl_cols[3].download_button(
            "PDF Report",
            data=render_pdf_report(result),
            file_name=f"{stem}_citeguard_report.pdf",
            mime="application/pdf",
            key="dl_ver_pdf",
        )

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
    """Render manuscript upload, local processing, and real extraction results."""
    st.set_page_config(page_title=APP_NAME, layout="wide")
    st.title(APP_NAME)
    st.subheader("PDF processing and citation extraction")
    st.write(
        "Upload one research manuscript PDF. CiteGuard extracts traceable text, "
        "bibliography entries, and in-text citations locally."
    )

    saved_results = _saved_results()
    if saved_results:
        current_saved = saved_results[0]
        saved_doc = current_saved["data"].get("document", {})
        saved_name = saved_doc.get("original_filename", current_saved["path"].name)
        with st.expander("Current Stored Research Paper"):
            st.write(f"**Stored paper:** {saved_name}")
            if st.button("Load current paper results", icon=":material/description:", key="load_current_saved"):
                loaded = current_saved["data"]
                loaded["output_json_path"] = str(current_saved["path"])
                st.session_state["processed_result"] = loaded
                st.session_state["loaded_saved_result"] = True
                st.success("Loaded the currently stored research paper.")

    uploaded_file = st.file_uploader(
        "Upload one scientific manuscript (PDF)",
        type=["pdf"],
        accept_multiple_files=False,
        key="manuscript_upload",
    )
    if uploaded_file is not None:
        st.caption(
            f"Selected: {uploaded_file.name} · "
            f"{uploaded_file.size:,} bytes ({uploaded_file.size / 1024:.1f} KB)"
        )

    with st.expander("LLM Provider Setup & Stage 3A Options"):
        env_provider = LLM_PROVIDER_FROM_ENV()
        default_idx = (
            _UI_PROVIDER_OPTIONS.index(env_provider)
            if env_provider in _UI_PROVIDER_OPTIONS
            else _UI_PROVIDER_OPTIONS.index("none")
        )
        env_stack = ProviderStackConfig.from_environment()
        st.write(
            "Select an inference provider for optional LLM claim processing and "
            "verification. Leave set to **`none`** to run CiteGuard fully offline "
            "with deterministic methods (4 GB RAM friendly). Paid providers are never "
            "selected automatically as fallbacks."
        )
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

        batch_size = st.number_input(
            "Batch size",
            min_value=1,
            max_value=50,
            value=LLM_BATCH_SIZE_FROM_ENV(),
            step=1,
        )
        run_claim_processing = st.toggle(
            "Enable LLM claim processing (Stage 3A)",
            value=False,
            disabled=(provider == "none"),
            help="Calls the selected external provider and requires an API key.",
        )
        pilot_processing = st.toggle(
            "Pilot test: process only 20 sentences",
            value=True,
            help="Processes the first 20 Stage 2 sentences to minimize free-tier usage.",
        )
        resume_incomplete_processing = st.toggle(
            "Resume incomplete checkpoint",
            value=True,
            help="Reuse successful local batches and process only remaining sentences.",
        )

    with st.expander("Verification Pipeline & Research Evaluation Options"):
        run_verification = st.toggle(
            "Run end-to-end verification pipeline (Stages 3B–8)",
            value=False,
            help="Classifies atomic claims, attributes citations, retrieves evidence, runs attribute alignment, dual verification, sentence corrections, and builds downloadable reports.",
        )
        allow_online_lookup = st.toggle(
            "Allow online scholarly search & direct URL retrieval",
            value=False,
            help="Fetches direct HTTP/HTTPS reference URLs and queries free official APIs (OpenAlex, arXiv, Semantic Scholar, PubMed, Europe PMC). No API keys required.",
        )
        enable_dual_verification = st.toggle(
            "Enable selective dual verification for disputed cited claims",
            value=True,
        )
        max_claims_verify = st.number_input(
            "Max factual claims to verify",
            min_value=1,
            max_value=200,
            value=30,
            step=5,
        )
        nli_opt = os.getenv("CITEGUARD_NLI_ENABLED", "0") == "1"
        dense_opt = os.getenv("CITEGUARD_DENSE_RETRIEVAL", "0") == "1"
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
        try:
            pdf_bytes = uploaded_file.getvalue()
            source_hash = hashlib.sha256(pdf_bytes).hexdigest()
            result = process_manuscript(pdf_bytes, uploaded_file.name)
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
                result["verification"] = run_verification_pipeline(
                    result,
                    llm=active_llm_manager,
                    local_pdf_dir=REFERENCE_PDFS_DIR,
                    cache_dir=CACHE_DIR,
                    allow_online_lookup=allow_online_lookup,
                    enable_dual_verification=enable_dual_verification,
                    max_claims_to_verify=int(max_claims_verify),
                    previous_verification=prior_ver,
                )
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
    with st.expander("Current Research Paper Storage"):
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
    with st.expander("Provider Health Check & Synthetic Pilot Benchmarks"):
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
