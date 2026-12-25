"""Tests for max_claims_to_verify enforcement, separation, resume, UI, and reports."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import settings
from modules.evidence_verification.aggregator import build_verification_summary
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def _make_stage2_with_claims(
    n_cited: int,
    n_non_factual: int = 0,
) -> dict:
    atomic_claims = []
    sentences = []
    citations = []
    for i in range(n_cited):
        sid = f"S{i + 1:06d}"
        cid = f"AC{i + 1:06d}"
        text = f"Model Alpha achieved {70 + (i % 25)}% accuracy on benchmark dataset {i + 1} [1]."
        sentences.append({"sentence_id": sid, "sentence": text, "page_number": 1, "paragraph_id": "P000001"})
        citations.append({
            "citation_id": f"C{i + 1}",
            "citation_marker": "[1]",
            "associated_sentence_id": sid,
            "reference_ids": ["1"],
            "mapped_reference_ids": ["1"],
            "mapping_status": "mapped",
            "page_number": 1,
        })
        atomic_claims.append({
            "atomic_claim_id": cid,
            "original_sentence_id": sid,
            "original_sentence": text,
            "atomic_claim_text": text,
            "page_number": 1,
            "paragraph_id": "P000001",
            "original_citation_markers": ["[1]"],
            "candidate_reference_ids": ["1"],
            "claim_identification_status": "factual_candidate",
            "claim_type": "externally_verifiable",
        })
    for j in range(n_non_factual):
        idx = n_cited + j + 1
        sid = f"S{idx:06d}"
        cid = f"AC{idx:06d}"
        text = "In this section, we outline the organization of the paper."
        sentences.append({"sentence_id": sid, "sentence": text, "page_number": 1, "paragraph_id": "P000002"})
        atomic_claims.append({
            "atomic_claim_id": cid,
            "original_sentence_id": sid,
            "original_sentence": text,
            "atomic_claim_text": text,
            "page_number": 1,
            "paragraph_id": "P000002",
            "original_citation_markers": [],
            "candidate_reference_ids": [],
            "claim_identification_status": "excluded_non_factual",
            "claim_type": "non_factual",
        })

    return {
        "schema_version": "1.2",
        "document": {"original_filename": "limit_test.pdf", "page_count": 3},
        "pages": [{"page_number": 1, "cleaned_text": "test", "original_text": "test"}],
        "sentences": sentences,
        "citations": citations,
        "citation_bearing_sentences": [],
        "citation_to_reference_mappings": [
            {
                "citation_id": "C1",
                "citation_marker": "[1]",
                "reference_ids": ["1"],
                "mapped_reference_ids": ["1"],
                "unresolved_reference_ids": [],
                "mapping_status": "mapped",
            }
        ],
        "unresolved_citations": [],
        "false_positive_citations": [],
        "publication_metadata": [],
        "uncertain_segments": [],
        "references": [
            {
                "reference_id": "1",
                "authors": "Smith, J.",
                "publication_year": 2024,
                "title": "Ref One",
                "doi": "10.1000/ref1",
                "source_page_range": "1",
                "original_text": "[1] Ref One (2024).",
            }
        ],
        "warnings": [],
        "claim_processing": {
            "sentences_attempted": len(sentences),
            "sentences_successfully_analysed": len(sentences),
            "sentences_failed": 0,
            "factual_candidate_sentences": n_cited,
            "excluded_sentences": n_non_factual,
            "atomic_claim_count": len(atomic_claims),
            "provider": "none",
            "model": "none",
            "batch_size": 10,
            "cache_hits": 0,
            "remaining_sentences": 0,
            "logical_api_requests": 0,
            "completed_batches": 1,
            "processing_warnings": [],
            "atomic_claims": atomic_claims,
        },
    }


def _evidence_map() -> dict:
    return {
        "1": {
            "title": "Ref One",
            "pages": [{"page_number": 1, "text": "Model Alpha achieved 80% accuracy on benchmark dataset 1."}],
            "doi": "10.1000/ref1",
            "availability_level": "FULL_TEXT",
        }
    }


def test_limit_100_of_150_defers_50_and_stops_verifying(monkeypatch):
    import modules.pipeline as pl

    verify_calls = 0
    real_verify = pl.verify_atomic_claim

    def _counting_verify(*args, **kwargs):
        nonlocal verify_calls
        verify_calls += 1
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(pl, "verify_atomic_claim", _counting_verify)

    stage2 = _make_stage2_with_claims(150, n_non_factual=5)
    ver = run_verification_pipeline(
        stage2,
        max_claims_to_verify=100,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    summary = ver["summary"]
    assert ver["max_claims_to_verify"] == 100
    assert summary["eligible_factual_claims"] == 150
    assert summary["evaluated_claims"] == 100
    assert summary["deferred_claims"] == 50
    assert summary["excluded_non_factual_statements"] == 5
    # Non-factual claims did NOT consume the limit, and NO calls ran after 100.
    assert verify_calls == 100

    # NOT_EVALUATED is never counted in verdict totals.
    verdict_total = (
        summary["supported_claims"]
        + summary["contradicted_claims"]
        + summary["insufficient_evidence_claims"]
        + summary["conflicting_verification_claims"]
        + summary["unavailable_sources"]
        + summary["processing_failures"]
    )
    assert verdict_total == 100

    deferred = [c for c in ver["claims"] if c.get("deferred_by_limit")]
    assert len(deferred) == 50
    for d in deferred:
        assert d["verification_pass_1"]["processing_status"] == "NOT_EVALUATED"
        assert d["verification_pass_1"]["explanation"] == (
            "Not evaluated because the configured maximum verification limit was reached."
        )
        assert d["final_verdict"] is None
        assert d["attributed_citation_markers"] == ["[1]"]
        assert d["attributed_reference_ids"] == ["1"]
        assert d["original_sentence"]


def test_limit_equal_and_exceeding_eligible_count():
    stage2 = _make_stage2_with_claims(4)
    ver_eq = run_verification_pipeline(
        stage2,
        max_claims_to_verify=4,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    assert ver_eq["summary"]["evaluated_claims"] == 4
    assert ver_eq["summary"]["deferred_claims"] == 0

    ver_hi = run_verification_pipeline(
        stage2,
        max_claims_to_verify=20,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    assert ver_hi["summary"]["evaluated_claims"] == 4
    assert ver_hi["summary"]["deferred_claims"] == 0


def test_resume_and_increase_limit_reuses_completed_without_duplicates(monkeypatch):
    import modules.pipeline as pl

    verify_calls = 0
    real_verify = pl.verify_atomic_claim

    def _counting_verify(*args, **kwargs):
        nonlocal verify_calls
        verify_calls += 1
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(pl, "verify_atomic_claim", _counting_verify)
    stage2 = _make_stage2_with_claims(6)

    # First run with limit 3
    run1 = run_verification_pipeline(
        stage2,
        max_claims_to_verify=3,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    assert verify_calls == 3
    assert run1["summary"]["evaluated_claims"] == 3
    assert run1["summary"]["deferred_claims"] == 3

    # Re-run with SAME limit 3 -> 0 new calls, no duplicates
    run2 = run_verification_pipeline(
        stage2,
        max_claims_to_verify=3,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
        previous_verification=run1,
    )
    assert verify_calls == 3
    assert len(run2["claims"]) == 6
    assert run2["summary"]["evaluated_claims"] == 3
    assert run2["summary"]["deferred_claims"] == 3

    # Increase limit to 5 -> only 2 newly deferred claims evaluated!
    run3 = run_verification_pipeline(
        stage2,
        max_claims_to_verify=5,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
        previous_verification=run2,
    )
    assert verify_calls == 5
    assert len(run3["claims"]) == 6
    assert run3["summary"]["evaluated_claims"] == 5
    assert run3["summary"]["deferred_claims"] == 1


def test_processing_failures_counted_separately():
    claims = [
        {"claim_class": "CITED_FACTUAL", "verification_pass_1": {"processing_status": "RETRIEVAL_FAILED"}},
        {"claim_class": "CITED_FACTUAL", "deferred_by_limit": True, "verification_pass_1": {"processing_status": "NOT_EVALUATED"}},
        {"claim_class": "CITED_FACTUAL", "final_verdict": "SUPPORTED", "verification_pass_1": {"processing_status": "COMPLETED", "verdict": "SUPPORTED"}},
    ]
    summary = build_verification_summary({"sentences": []}, claims, [], max_claims_to_verify=2)
    assert summary["eligible_factual_claims"] == 3
    assert summary["evaluated_claims"] == 2
    assert summary["deferred_claims"] == 1
    assert summary["processing_failures"] == 1
    assert summary["supported_claims"] == 1
    assert summary["insufficient_evidence_claims"] == 0


def test_reports_separate_evaluated_and_deferred_claims():
    stage2 = _make_stage2_with_claims(4)
    stage2["verification"] = run_verification_pipeline(
        stage2,
        max_claims_to_verify=2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )

    js = json.loads(render_json_report(stage2).decode("utf-8"))
    assert js["verification"]["max_claims_to_verify"] == 2
    assert js["verification"]["summary"]["evaluated_claims"] == 2
    assert js["verification"]["summary"]["deferred_claims"] == 2

    md = render_markdown_report(stage2)
    assert "Configured max verification limit:** `2`" in md
    assert "## 5. Evaluated Cited Factual Claim Results" in md
    assert "## 6B. Not Evaluated Claims (Deferred by Verification Limit)" in md
    assert "Not evaluated because the configured maximum verification limit was reached." in md

    hr = render_html_report(stage2)
    assert "<h2>Evaluated Claim-Level Verification Results</h2>" in hr
    assert "<h2>Not Evaluated Claims (Deferred by Verification Limit)</h2>" in hr

    pdf_bytes = render_pdf_report(stage2)
    assert pdf_bytes[:4] == b"%PDF"


def test_streamlit_ui_separates_evaluated_and_deferred_claims(tmp_path: Path, monkeypatch):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    stage2 = _make_stage2_with_claims(4)
    stage2["verification"] = run_verification_pipeline(
        stage2,
        max_claims_to_verify=2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    (processed_dir / "limit_test.json").write_text(json.dumps(stage2), encoding="utf-8")

    monkeypatch.setattr(settings, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(settings, "PROCESSED_DIR", processed_dir)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
    ).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception

    assert any("2 of 4 eligible claims evaluated" in info.value for info in app.info)
    assert any("2 eligible claim(s) were not evaluated" in w.value for w in app.warning)
    assert any(exp.label == "Not Evaluated Claims" for exp in app.expander)
    assert any("Cited Factual (2)" == t.label for t in app.tabs)
