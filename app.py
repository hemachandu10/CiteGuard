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
from modules.llm_provider.model_config import ProviderConfig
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

    st.caption(
        f"Decomposition: `{ver.get('decomposition_source')}` · "
        f"Retrieval: `{ver.get('retrieval_backend')}` · "
        f"NLI: `{ver.get('nli_backend')}` · "
        f"LLM: `{ver.get('llm_provider') or 'none'}` / `{ver.get('llm_model') or 'none'}` · "
        "Note: CiteGuard is an evidence-auditing framework, not an absolute truth engine."
    )

    claims = ver.get("claims") or []
    cited = [c for c in claims if c.get("claim_class") == "CITED_FACTUAL"]
    uncited = [c for c in claims if c.get("claim_class") == "UNCITED_FACTUAL"]
    excluded = [c for c in claims if c.get("claim_class") == "NON_FACTUAL"]
    uncertain = [c for c in claims if c.get("claim_class") == "CLASSIFICATION_UNCERTAIN"]
    aggs = ver.get("citation_aggregations") or []

    v_cited, v_uncited, v_excl, v_agg, v_dl = st.tabs(
        [
            f"Cited Factual ({len(cited)})",
            f"Uncited Factual ({len(uncited)})",
            f"Excluded Non-Factual ({len(excluded)})",
            f"Citation Aggregation ({len(aggs)})",
            "Download Reports",
        ]
    )

    def _render_claim_card(c: dict[str, Any]) -> None:
        p1 = c.get("verification_pass_1") or {}
        dual = c.get("dual_verification") or {}
        status_label = c.get("final_verdict") or p1.get("processing_status") or "NOT_EVALUATED"
        with st.expander(f"`{c.get('atomic_claim_id')}` · {status_label} · {str(c.get('atomic_claim_text', ''))[:90]}"):
            st.markdown(f"**Atomic claim:** {c.get('atomic_claim_text')}")
            st.markdown(f"**Original sentence (Page {c.get('page_number')}, Para `{c.get('paragraph_id')}`):** {c.get('original_sentence')}")
            st.caption(
                f"Citation markers: {', '.join(c.get('attributed_citation_markers') or []) or 'None'} · "
                f"Ref IDs: {', '.join(c.get('attributed_reference_ids') or []) or 'None'} · "
                f"Attribution: `{c.get('attribution_status')}` · "
                f"Status: `{p1.get('processing_status')}` · "
                f"Availability: `{p1.get('availability_level')}`"
            )
            if p1.get("evidence_source_title"):
                st.write(
                    f"**Evidence source:** {p1.get('evidence_source_title')} "
                    f"(DOI: {p1.get('evidence_doi') or 'N/A'}, Page: {p1.get('evidence_page') or 'N/A'})"
                )
            if p1.get("evidence_quote"):
                st.info(
                    f"Quote (verified={p1.get('quote_verified_in_source')}): \"{p1.get('evidence_quote')}\""
                )
            if p1.get("attribute_comparisons"):
                st.markdown("**Scientific attribute comparisons**")
                st.dataframe(p1["attribute_comparisons"], hide_index=True)
            if p1.get("mismatch_categories"):
                st.write("**Mismatch categories:** " + ", ".join(p1["mismatch_categories"]))
            if p1.get("explanation"):
                st.write("**Explanation:** " + str(p1["explanation"]))
            if p1.get("correction_suggestion"):
                st.success("**Suggested correction:** " + str(p1["correction_suggestion"]))
            if dual.get("triggered"):
                st.markdown("**Dual verification result**")
                s2 = dual.get("second_result") or {}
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
            st.info("No cited factual claims detected.")

    with v_uncited:
        if uncited:
            for c in uncited:
                _render_claim_card(c)
        else:
            st.info("No uncited factual claims detected.")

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


def LLM_PROVIDER_FROM_ENV() -> str:
    return os.getenv("CITEGUARD_LLM_PROVIDER", "openai").strip().lower()


def LLM_MODEL_FROM_ENV() -> str:
    return os.getenv("CITEGUARD_LLM_MODEL", "gpt-4o-mini")


def LLM_BASE_URL_FROM_ENV() -> str:
    return os.getenv(
        "CITEGUARD_LLM_BASE_URL", "https://api.openai.com/v1"
    ).rstrip("/")


def LLM_BATCH_SIZE_FROM_ENV() -> int:
    try:
        return max(1, int(os.getenv("CITEGUARD_LLM_BATCH_SIZE", "10")))
    except ValueError:
        return 10


def LLM_API_KEY_FROM_ENV() -> str:
    return (
        os.getenv("CITEGUARD_LLM_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    )


def _saved_results() -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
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
        with st.expander("View previous or resumable results"):
            options = {
                f"{item['data'].get('document', {}).get('original_filename', item['path'].name)} "
                f"- {item['path'].name}": item
                for item in saved_results
            }
            selected_saved = st.selectbox(
                "Previously processed manuscript",
                list(options),
                key="previous_processed_result",
            )
            if st.button("Load previous result", icon=":material/history:", key="load_previous"):
                selected = options[selected_saved]
                loaded = selected["data"]
                loaded["output_json_path"] = str(selected["path"])
                st.session_state["processed_result"] = loaded
                st.session_state["loaded_saved_result"] = True
                st.success("Loaded the saved processed manuscript.")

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

    with st.expander("Stage 3A LLM setup"):
        st.write(
            "Claim processing uses an external LLM only when enabled. "
            "A paid API is not required for Stage 2. Configure API access and "
            "a lower-cost JSON-capable model before enabling this section."
        )
        provider = st.selectbox(
            "LLM provider",
            ["openai", "openai-compatible", "none"],
            index=0 if LLM_PROVIDER_FROM_ENV() == "openai" else
            (1 if LLM_PROVIDER_FROM_ENV() == "openai-compatible" else 2),
        )
        model = st.text_input("Model", value=LLM_MODEL_FROM_ENV())
        base_url = st.text_input(
            "OpenAI-compatible base URL",
            value=LLM_BASE_URL_FROM_ENV(),
        )
        batch_size = st.number_input(
            "Batch size",
            min_value=1,
            max_value=50,
            value=LLM_BATCH_SIZE_FROM_ENV(),
            step=1,
        )
        run_claim_processing = st.toggle(
            "Enable LLM claim processing",
            value=False,
            help="Calls the configured external provider and requires an API key.",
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
        if not LLM_API_KEY_FROM_ENV():
            st.warning(
                "No API key is configured. Set CITEGUARD_LLM_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, or GOOGLE_API_KEY in the local .env file."
            )

    with st.expander("Verification Pipeline & Research Evaluation Options"):
        run_verification = st.toggle(
            "Run end-to-end verification pipeline (Stages 3B–8)",
            value=False,
            help="Classifies atomic claims, attributes citations, retrieves evidence, runs attribute alignment, dual verification, and builds downloadable reports.",
        )
        allow_online_lookup = st.toggle(
            "Allow online scholarly search (OpenAlex, arXiv, Semantic Scholar, PubMed, Europe PMC)",
            value=False,
            help="Queries free official scholarly APIs for cited papers and uncited factual claims. Never fabricates metadata.",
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
            if run_claim_processing:
                llm_config = LLMConfig(
                    provider=provider,
                    model=model.strip() or "gpt-4o-mini",
                    api_key=LLM_API_KEY_FROM_ENV() or None,
                    base_url=base_url.rstrip("/") or "https://api.openai.com/v1",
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
                    claim_data = process_claims(
                        result,
                        create_llm_client(llm_config),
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
                ver_llm = None
                if run_claim_processing:
                    override = ProviderConfig(
                        provider=provider,
                        model=model.strip() or "openai/gpt-oss-20b",
                        api_key=LLM_API_KEY_FROM_ENV() or None,
                        base_url=base_url.rstrip("/") or "https://api.openai.com/v1",
                    )
                    candidate_mgr = create_provider_manager(
                        primary_override=override,
                        cache_dir=CACHE_DIR,
                    )
                    if candidate_mgr.has_configured_provider():
                        ver_llm = candidate_mgr
                result["verification"] = run_verification_pipeline(
                    result,
                    llm=ver_llm,
                    local_pdf_dir=REFERENCE_PDFS_DIR,
                    cache_dir=CACHE_DIR,
                    allow_online_lookup=allow_online_lookup,
                    enable_dual_verification=enable_dual_verification,
                    max_claims_to_verify=int(max_claims_verify),
                )
            saved_pdf_path = save_uploaded_pdf(pdf_bytes, uploaded_file.name, UPLOADS_DIR)
            result["document"]["stored_filename"] = saved_pdf_path.name
            result["document"]["stored_path"] = str(saved_pdf_path)
            result["source_sha256"] = source_hash
            output_path = save_processed_json(result, uploaded_file.name, PROCESSED_DIR)
            result["output_json_path"] = str(output_path)
            st.session_state["processed_result"] = result
            logger.info("Saved uploaded manuscript and result JSON: %s", output_path)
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
        "citation extraction, reference mapping, optional free-tier multi-provider "
        "LLM fallback (OpenRouter/Groq/Google), Stage 3A claim identification "
        "and decomposition, Stage 3B atomic classification & claim–citation "
        "attribution, BM25+TF-IDF evidence retrieval, 5-source scholarly API "
        "adapters, 11-category scientific attribute alignment, selective dual "
        "verification, citation-level aggregation, synthetic pilot benchmarks, "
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
