"""Tests for unlimited eligible-claim verification, provider-pause recovery, and concise reports."""

from __future__ import annotations

import json
from pathlib import Path

from modules.claim_identification.llm_service import RateLimitError
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def _stage2_claims(n_cited: int, n_non_factual: int = 0) -> dict:
    sentences = []
    citations = []
    atomic_claims = []
    for i in range(n_cited):
        sid = f"S{i + 1:06d}"
        cid = f"AC{i + 1:06d}"
        text = f"Model Alpha achieved {70 + (i % 25)}% accuracy on dataset {i + 1} [1]."
        sentences.append({"sentence_id": sid, "sentence": text, "page_number": 1 + (i // 20), "paragraph_id": "P000001"})
        citations.append({
            "citation_id": f"C{i + 1}",
            "citation_marker": "[1]",
            "associated_sentence_id": sid,
            "reference_ids": ["1"],
            "mapped_reference_ids": ["1"],
            "mapping_status": "mapped",
            "page_number": 1 + (i // 20),
        })
        atomic_claims.append({
            "atomic_claim_id": cid,
            "original_sentence_id": sid,
            "original_sentence": text,
            "atomic_claim_text": text,
            "page_number": 1 + (i // 20),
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
        text = "The remainder of this paper is organized as follows."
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
        "document": {"original_filename": "unlimited_test.pdf", "page_count": 7},
        "pages": [{"page_number": 1, "cleaned_text": "raw duplicate text " * 200, "original_text": "raw duplicate text " * 200}],
        "sentences": sentences,
        "citations": citations,
        "references": [{"reference_id": "1", "title": "Ref One", "original_text": "[1] Ref One (2024)."}],
        "warnings": [],
        "claim_processing": {
            "atomic_claim_count": len(atomic_claims),
            "atomic_claims": atomic_claims,
        },
    }


def _evidence_map() -> dict:
    return {
        "1": {
            "title": "Ref One",
            "pages": [{"page_number": 1, "text": "Model Alpha achieved 80% accuracy on dataset 1."}],
            "doi": "10.1000/ref1",
            "availability_level": "FULL_TEXT",
        }
    }


def test_default_pipeline_verifies_all_120_eligible_claims_without_limit():
    stage2 = _stage2_claims(120, n_non_factual=6)
    progress_calls: list[tuple[int, int]] = []

    ver = run_verification_pipeline(
        stage2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
        progress_callback=lambda done, total, _lbl: progress_calls.append((done, total)),
    )
    summary = ver["summary"]
    assert ver["max_claims_to_verify"] is None
    assert summary["eligible_factual_claims"] == 120
    assert summary["evaluated_claims"] == 120
    assert summary["deferred_claims"] == 0
    assert summary["excluded_non_factual_statements"] == 6
    assert progress_calls[-1] == (120, 120)


def test_provider_quota_exhaustion_pauses_safely_and_resumes_without_duplicates(monkeypatch):
    import modules.pipeline as pl

    real_verify = pl.verify_atomic_claim
    calls = 0

    def _fail_after_3(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RateLimitError("All free providers exhausted.")
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(pl, "verify_atomic_claim", _fail_after_3)
    stage2 = _stage2_claims(6)

    paused = run_verification_pipeline(
        stage2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )
    paused_claims = [c for c in paused["claims"] if c.get("paused_by_provider")]
    assert len(paused_claims) == 3
    assert all(c["final_verdict"] is None for c in paused_claims)
    assert all(c["verification_pass_1"]["processing_status"] == "NOT_EVALUATED" for c in paused_claims)

    # Restore provider and resume -> only remaining 3 claims verified, no duplicates!
    monkeypatch.setattr(pl, "verify_atomic_claim", real_verify)
    resumed = run_verification_pipeline(
        stage2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
        previous_verification=paused,
    )
    assert len(resumed["claims"]) == 6
    assert not any(c.get("paused_by_provider") for c in resumed["claims"])
    assert resumed["summary"]["evaluated_claims"] == 6
    assert resumed["summary"]["deferred_claims"] == 0


def test_concise_reports_share_counts_and_omit_duplicate_raw_data():
    stage2 = _stage2_claims(10, n_non_factual=2)
    stage2["verification"] = run_verification_pipeline(
        stage2,
        enable_dual_verification=False,
        provided_evidence_map=_evidence_map(),
    )

    js = json.loads(render_json_report(stage2).decode("utf-8"))
    # No raw duplicate PDF pages or sentences in user-facing JSON report
    assert "pages" not in js
    assert "sentences" not in js
    assert len(js["verification"]["claims"]) == 10
    assert "issue_claim_ids" in js["verification"]
    assert "issues" not in js["verification"]

    s = js["verification"]["summary"]
    assert s["eligible_factual_claims"] == 10
    assert s["evaluated_claims"] == 10
    assert s["deferred_claims"] == 0

    md = render_markdown_report(stage2)
    hr = render_html_report(stage2)
    pdf = render_pdf_report(stage2)

    assert "Eligible factual claims:** 10" in md
    assert "Evaluated claims:** 10 / 10" in md
    assert "Research Paper Review" in hr
    assert "<pre>" not in hr  # No duplicate Markdown dump inside HTML
    assert pdf[:4] == b"%PDF"
