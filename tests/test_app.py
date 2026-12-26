"""Streamlit UI smoke test for processing and displaying a manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from streamlit.testing.v1 import AppTest

from config import settings


def _sample_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Prior work confirms this result [1].")
    page.insert_text((72, 100), "References")
    page.insert_text(
        (72, 122),
        "[1] Smith, J. (2022). A reliable example article title.",
    )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _diagnostic_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Prior work confirms this result [1].")
    page.insert_text((72, 92), "The claim is also attributed to (Taylor, 2020).")
    page.insert_text((72, 112), "Benchmark accuracy = 95% (SKINSET 2021).")
    page.insert_text((72, 132), "References")
    page.insert_text(
        (72, 154),
        "[1] Smith, J. (2022). A reliable example article title.",
    )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _metadata_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((40, 72), "Citation: Doe J (2024). Publisher article title.")
    page.insert_text((40, 86), "Journal of Tests, 12, 1-8.")
    page.insert_text((250, 72), "Abstract: This scientific content is retained.")
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _disable_verification_for_stage2_test(app: AppTest) -> None:
    """Explicitly select Manual mode + offline LLM + verification OFF for Stage 2-only assertions."""
    mode = next(r for r in app.radio if r.label == "Configuration mode")
    mode.set_value("Manual").run()
    llm_mode = next(s for s in app.selectbox if s.label == "LLM claim processing mode")
    llm_mode.set_value("offline").run()
    ver_toggle = next(t for t in app.toggle if "verification pipeline" in (t.label or "").lower())
    ver_toggle.set_value(False).run()


def test_streamlit_process_button_displays_results_and_saves_json(
    tmp_path: Path, monkeypatch
) -> None:
    upload_directory = tmp_path / "uploads"
    processed_directory = tmp_path / "processed"
    monkeypatch.setattr(settings, "UPLOADS_DIR", upload_directory)
    monkeypatch.setattr(settings, "PROCESSED_DIR", processed_directory)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
    ).run()
    _disable_verification_for_stage2_test(app)
    app.file_uploader[0].upload("stage2-test.pdf", _sample_pdf()).run()
    assert not app.exception
    assert app.button[0].disabled is False

    app.button[0].click().run()

    assert not app.exception
    assert len(app.metric) == 6
    assert [metric.value for metric in app.metric] == ["1", "1", "1", "1", "1", "0"]
    assert len(app.tabs) == 5
    saved_uploads = list(upload_directory.glob("*.pdf"))
    saved_results = list(processed_directory.glob("*.json"))
    assert len(saved_uploads) == 1
    assert len(saved_results) == 1
    assert json.loads(saved_results[0].read_text(encoding="utf-8"))["citations"]


def test_mapping_filter_and_unresolved_diagnostics_are_visible(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
    ).run()
    _disable_verification_for_stage2_test(app)
    app.file_uploader[0].upload("diagnostics.pdf", _diagnostic_pdf()).run()
    app.button[0].click().run()

    assert not app.exception
    mapping_table = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Status" in dataframe.value.columns
    )
    assert len(mapping_table) == 2
    assert app.segmented_control[0].options == [
        "All",
        "Mapped",
        "Unresolved",
        "Partially mapped",
        "Ambiguous",
    ]
    app.segmented_control[0].set_value("Unresolved").run()

    assert not app.exception
    filtered_mapping = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Status" in dataframe.value.columns
    )
    assert len(filtered_mapping) == 1
    assert filtered_mapping.iloc[0]["Status"] == "unresolved"
    diagnostics_table = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Original citation marker" in dataframe.value.columns
    )
    assert diagnostics_table.iloc[0]["Original citation marker"] == (
        "(Taylor, 2020)"
    )
    assert diagnostics_table.iloc[0]["PDF page"] == 1
    assert diagnostics_table.iloc[0]["Reason"]
    false_positive_table = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Original expression" in dataframe.value.columns
    )
    assert false_positive_table.iloc[0]["Original expression"] == (
        "(SKINSET 2021)"
    )


def test_excluded_publication_metadata_is_distinct_in_processing_warnings(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
    ).run()
    _disable_verification_for_stage2_test(app)
    app.file_uploader[0].upload("metadata.pdf", _metadata_pdf()).run()
    app.button[0].click().run()

    assert not app.exception
    metadata_table = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Metadata category" in dataframe.value.columns
    )
    assert metadata_table.iloc[0]["Metadata category"] == "Recommended Citation"
    assert metadata_table.iloc[0]["PDF page"] == 1
    assert "Doe J (2024)" in metadata_table.iloc[0]["Original text"]
    assert metadata_table.iloc[0]["Reason for exclusion"]
    assert all(
        "Original expression" not in dataframe.value.columns
        for dataframe in app.dataframe
    )


def test_legacy_saved_json_loads_without_source_hash(
    tmp_path: Path, monkeypatch
) -> None:
    processed_directory = tmp_path / "processed"
    processed_directory.mkdir()
    legacy = {
        "document": {
            "original_filename": "legacy.pdf",
            "page_count": 1,
            "stored_filename": None,
            "stored_path": None,
        },
        "pages": [],
        "citations": [],
        "references": [],
        "sentences": [],
        "citation_bearing_sentences": [],
        "citation_to_reference_mappings": [],
        "unresolved_citations": [],
        "false_positive_citations": [],
        "publication_metadata": [],
        "uncertain_segments": [],
        "warnings": [],
        "claim_processing": {
            "sentences_attempted": 1,
            "sentences_successfully_analysed": 1,
            "sentences_failed": 0,
            "factual_candidate_sentences": 1,
            "excluded_sentences": 0,
            "atomic_claim_count": 1,
            "provider": "openai-compatible",
            "model": "openai/gpt-oss-20b",
            "batch_size": 5,
            "cache_hits": 0,
            "remaining_sentences": 0,
            "logical_api_requests": 1,
            "completed_batches": 1,
            "processing_warnings": [],
            "atomic_claims": [{
                "atomic_claim_id": "AC000001",
                "original_sentence_id": "S000001",
                "original_sentence": "Legacy factual statement.",
                "atomic_claim_text": "Legacy factual statement.",
                "page_number": 1,
                "paragraph_id": "P000001",
                "original_citation_markers": [],
                "candidate_reference_ids": [],
                "claim_identification_status": "factual_candidate",
                "claim_type": "externally_verifiable",
            }],
        },
    }
    (processed_directory / "legacy.json").write_text(
        json.dumps(legacy), encoding="utf-8"
    )
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", processed_directory)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
    ).run()

    assert not app.exception
    app.button[0].click().run()
    assert not app.exception


def test_provider_selector_lists_all_supported_providers_and_hides_keys(monkeypatch) -> None:
    secret_groq = "gsk_DO_NOT_EXPOSE_THIS_SECRET_123456"
    secret_google = "AIzaDO_NOT_EXPOSE_THIS_SECRET_123456"
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "none")
    monkeypatch.setenv("GROQ_API_KEY", secret_groq)
    monkeypatch.setenv("GOOGLE_API_KEY", secret_google)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
    ).run()
    assert not app.exception

    provider_box = next(sb for sb in app.selectbox if sb.label == "LLM provider")
    assert provider_box.options == ["groq", "google", "openrouter", "openai-compatible", "openai", "none"]
    assert provider_box.value == "none"

    # Switch to groq -> model defaults cleanly and secret is NEVER rendered
    provider_box.set_value("groq").run()
    assert not app.exception
    model_box = next(ti for ti in app.text_input if ti.label == "Model")
    assert model_box.value == "openai/gpt-oss-20b"
    all_text = " ".join(c.value for c in app.caption) + " " + " ".join(w.value for w in app.warning)
    assert secret_groq not in all_text
    assert secret_google not in all_text
    assert "configured (hidden)" in all_text

    # Switch to google -> model defaults to gemini-2.0-flash and secret stays hidden
    provider_box = next(sb for sb in app.selectbox if sb.label == "LLM provider")
    provider_box.set_value("google").run()
    assert not app.exception
    model_box = next(ti for ti in app.text_input if ti.label == "Model")
    assert model_box.value == "gemini-2.0-flash"
    all_text = " ".join(c.value for c in app.caption) + " " + " ".join(w.value for w in app.warning)
    assert secret_google not in all_text
    assert "configured (hidden)" in all_text


def test_offline_end_to_end_verification_renders_sentence_corrections_tab(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "none")

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
    ).run()
    # Automatic mode now runs end-to-end verification by default (no toggle needed!)
    app.file_uploader[0].upload("offline-verify.pdf", _sample_pdf()).run()
    app.button[0].click().run()

    assert not app.exception
    tab_labels = [t.label for t in app.tabs]
    assert any(label.startswith("Suggested Improvements") for label in tab_labels)
    assert any(label.startswith("Download Report") for label in tab_labels)
    assert any(label.startswith("Fix First") for label in tab_labels)
    assert any(label.startswith("All Claims") for label in tab_labels)
    assert any(label.startswith("Missing Citations") for label in tab_labels)
    assert any(label.startswith("References") for label in tab_labels)
    assert not any("max factual claims" in (ni.label or "").lower() for ni in app.number_input)

