"""Tests for fully automatic processing configuration in the CiteGuard UI."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import settings


def test_manual_technical_controls_removed_and_offline_mode_reported(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "none")

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception

    # Manual batch size, pilot 20-sentence, Stage 3A toggle, and resume toggle are gone
    assert not any("batch size" in (ni.label or "").lower() for ni in app.number_input)
    toggle_labels = [(t.label or "").lower() for t in app.toggle]
    assert not any("pilot test" in lbl for lbl in toggle_labels)
    assert not any("resume incomplete checkpoint" in lbl for lbl in toggle_labels)
    assert not any("enable llm claim processing" in lbl for lbl in toggle_labels)

    captions = " ".join(c.value for c in app.caption)
    assert "Automatic offline deterministic" in captions
    assert "Auto-checkpoint enabled" in captions


def test_configured_provider_reports_automatic_ai_mode_without_exposing_key(tmp_path: Path, monkeypatch):
    secret = "gsk_SUPER_SECRET_KEY_VALUE_999999"
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", secret)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception

    captions = " ".join(c.value for c in app.caption)
    assert "Automatic AI-assisted" in captions
    assert "groq" in captions
    assert secret not in captions


def test_interrupted_saved_paper_is_labeled_partial_not_completed(tmp_path: Path, monkeypatch):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    partial_doc = {
        "schema_version": "1.2",
        "document": {"original_filename": "partial.pdf", "page_count": 6},
        "pages": [],
        "sentences": [],
        "citations": [],
        "references": [],
        "warnings": [],
        "claim_processing": {"partial_processing": True, "unprocessed_sentence_ids": ["S10"]},
        "verification": {"summary": {"deferred_claims": 4, "processing_failures": 0}},
    }
    (processed_dir / "partial.json").write_text(json.dumps(partial_doc), encoding="utf-8")
    monkeypatch.setattr(settings, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(settings, "PROCESSED_DIR", processed_dir)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception
    md_text = " ".join(m.value for m in app.markdown)
    info_text = " ".join(i.value for i in app.info)
    assert "Partial / Interrupted" in md_text
    assert "continue from saved checkpoints" in info_text
