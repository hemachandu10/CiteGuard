"""Tests for Automatic/Manual processing configuration, backend wiring, and report metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config import settings
from config.processing_config import clamp_batch_size, resolve_processing_config
from modules.evidence_retrieval.cited_resolver import resolve_cited_reference
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def test_batch_size_validation_rejects_out_of_range():
    assert clamp_batch_size(1) == 1
    assert clamp_batch_size(10) == 10
    assert clamp_batch_size(30) == 30
    with pytest.raises(ValueError):
        clamp_batch_size(0)
    with pytest.raises(ValueError):
        clamp_batch_size(31)


def test_automatic_mode_defaults_and_missing_key_never_enables_llm():
    cfg_no_key = resolve_processing_config(
        config_mode="automatic",
        provider="groq",
        model="openai/gpt-oss-20b",
        has_api_key=False,
        run_verification=True,
    )
    assert cfg_no_key["config_mode"] == "automatic"
    assert cfg_no_key["effective"]["llm_claim_processing_enabled"] is False
    assert cfg_no_key["effective"]["analysis_mode_label"] == "Offline deterministic"
    assert cfg_no_key["effective"]["batch_size"] == 10
    assert cfg_no_key["effective"]["pilot_mode"] is False

    cfg_with_key = resolve_processing_config(
        config_mode="automatic",
        provider="groq",
        model="openai/gpt-oss-20b",
        has_api_key=True,
        run_verification=True,
    )
    assert cfg_with_key["effective"]["llm_claim_processing_enabled"] is True
    assert cfg_with_key["effective"]["analysis_mode_label"] == "Automatic AI-assisted"


def test_manual_mode_applies_overrides_and_warns_when_key_missing():
    cfg = resolve_processing_config(
        config_mode="manual",
        llm_mode="enabled",
        provider="groq",
        model="openai/gpt-oss-20b",
        has_api_key=False,
        batch_size=15,
        pilot_mode=True,
        run_verification=True,
        allow_online_search=True,
        allow_direct_url=False,
        enable_dual_verification=False,
    )
    assert cfg["requested"]["batch_size"] == 15
    assert cfg["effective"]["batch_size"] == 15
    assert cfg["effective"]["pilot_mode"] is True
    assert cfg["effective"]["pilot_sentence_limit"] == 20
    assert cfg["effective"]["allow_online_search"] is True
    assert cfg["effective"]["allow_direct_url"] is False
    assert cfg["effective"]["enable_dual_verification"] is False
    assert cfg["effective"]["llm_claim_processing_enabled"] is False
    assert cfg["warnings"]


def test_direct_url_and_online_disabled_make_no_external_calls():
    ref = {
        "reference_id": "1",
        "title": "Example Blog",
        "original_text": "[1] Example Blog. https://example.com/paper",
    }
    res = resolve_cited_reference(ref, allow_online=False, allow_direct_url=False)
    assert res["status"] == "SOURCE_UNAVAILABLE"
    assert "disabled" in str(res["reason"]).lower()


def test_pipeline_execution_stats_and_pilot_reports_marked_incomplete():
    stage2 = {
        "schema_version": "1.2",
        "document": {"original_filename": "cfg_test.pdf", "page_count": 2},
        "sentences": [
            {"sentence_id": "S1", "text": "Model X achieved 98% accuracy [1].", "page_number": 1, "paragraph_id": "P1"}
        ],
        "citations": [
            {
                "associated_sentence_id": "S1",
                "citation_marker": "[1]",
                "reference_ids": ["1"],
                "mapped_reference_ids": ["1"],
                "mapping_status": "mapped",
            }
        ],
        "references": [{"reference_id": "1", "title": "Model Study", "original_text": "[1] Model Study."}],
        "publication_metadata": [],
        "warnings": [],
    }
    cfg = resolve_processing_config(
        config_mode="manual",
        llm_mode="offline",
        provider="none",
        pilot_mode=True,
        run_verification=True,
        enable_dual_verification=True,
    )
    ver = run_verification_pipeline(
        stage2,
        provided_evidence_map={
            "1": {"title": "Model Study", "pages": [{"page_number": 1, "text": "Model X achieved 92% accuracy."}]}
        },
        enable_dual_verification=True,
        configuration_meta=cfg,
    )
    assert ver["configuration"]["effective"]["pilot_mode"] is True
    assert ver["execution_stats"]["dual_verification_selected_count"] == 1
    assert ver["execution_stats"]["dual_verification_completed_count"] == 1

    full = {**stage2, "verification": ver}
    js = json.loads(render_json_report(full).decode("utf-8"))
    assert js["overall_analysis_complete"] is False
    assert js["configuration"]["effective"]["pilot_mode"] is True
    assert js["verification"]["execution_stats"]["dual_verification_completed_count"] == 1

    md = render_markdown_report(full)
    hr = render_html_report(full)
    assert "Pilot test run" in md
    assert "Pilot test run" in hr
    assert render_pdf_report(full)[:4] == b"%PDF"


def test_streamlit_automatic_hides_manual_controls_and_manual_reveals_them(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "none")

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception
    # Automatic mode is default -> no manual batch size / pilot test controls visible
    mode_radio = next(r for r in app.radio if r.label == "Configuration mode")
    assert mode_radio.value == "Automatic"
    assert not any("batch size" in (ni.label or "").lower() for ni in app.number_input)
    assert not any("pilot test" in (t.label or "").lower() for t in app.toggle)

    # Switch to Manual -> controls appear
    mode_radio.set_value("Manual").run()
    assert not app.exception
    assert any("batch size" in (ni.label or "").lower() for ni in app.number_input)
    assert any("pilot test" in (t.label or "").lower() for t in app.toggle)
    assert any("direct url retrieval" in (t.label or "").lower() for t in app.toggle)
    ver_toggle = next(t for t in app.toggle if "verification pipeline" in (t.label or "").lower())
    assert ver_toggle.value is True
    ver_toggle.set_value(False).run()
    assert not app.exception
    assert any("Preparation-only mode" in i.value for i in app.info)
