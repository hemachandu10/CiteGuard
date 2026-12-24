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
    CHECKPOINT_DIR,
    PROCESSED_DIR,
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
                "No API key is configured. Set CITEGUARD_LLM_API_KEY or "
                "OPENAI_API_KEY in the local .env file."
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
    st.subheader("Pipeline status")
    st.write(
        "- **Implemented:** local PDF validation, section-aware text and "
        "publication-metadata segmentation, reference parsing, rule-based "
        "citation extraction, reference mapping, and optional LLM-based "
        "Stage 3A claim identification and atomic decomposition."
    )
    st.write(
        "- **Planned:** final claim classification, external evidence retrieval, "
        "evidence verification, mismatch detection, and reporting."
    )
    st.caption(
        "Citation-bearing sentences are candidates only; claim identification and "
        "verification are not implemented in Stage 2."
    )


if __name__ == "__main__":
    main()
