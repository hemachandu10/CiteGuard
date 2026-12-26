"""Regression tests for topical relevance safety gating and restructured UI."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import settings
from modules.evidence_verification.sentence_corrector import (
    CorrectionStatus,
    build_sentence_corrections,
)
from modules.evidence_verification.verifier import (
    assess_topical_relevance,
    verify_atomic_claim,
)


def test_cardiology_unrelated_paper_cannot_overwrite_corpus_percentages():
    claim = {
        "atomic_claim_id": "AC000063",
        "original_sentence_id": "S000063",
        "original_sentence": "Estimated with 95% confidence that between 0.6% and 6.8% of the full corpus could be reproduced.",
        "atomic_claim_text": "estimated with 95% confidence that between 0.6% and 6.8% of the full corpus could be reproduced.",
        "page_number": 3,
        "paragraph_id": "P000020",
        "attributed_citation_markers": [],
        "attributed_reference_ids": [],
        "attribution_status": "UNCITED",
    }
    unrelated_passage = {
        "text": (
            "In patients undergoing coronary revascularization for acute coronary syndrome, "
            "major adverse cardiac event rates were 16.5% in the high-risk cohort and 6.9% "
            "in the low-risk cohort with 95% confidence intervals."
        ),
        "source_title": "Evolution of Risk Stratification and Prognostic Prediction in Coronary Revascularization for Acute Coronary Syndrome",
        "page_number": 1,
        "availability_level": "ABSTRACT_ONLY",
    }

    rel = assess_topical_relevance(
        claim["atomic_claim_text"],
        unrelated_passage["text"],
        source_title=unrelated_passage["source_title"],
    )
    assert rel["level"] == "LOW"

    res = verify_atomic_claim(claim, [unrelated_passage], cache_role="uncited_pass1")
    # Even if a quote can be extracted verbatim, unrelated evidence MUST NOT contradict or swap numbers.
    assert res["evidence_relevance"] == "LOW"
    assert res["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert res["correction_suggestion"] is None
    assert "NUMERICAL_MISMATCH" not in res["mismatch_categories"]
    assert "16.5%" not in str(res.get("correction_suggestion") or "")
    assert "6.9%" not in str(res.get("correction_suggestion") or "")

    # Even if a caller somehow passed CONTRADICTED with evidence_relevance=LOW,
    # sentence_corrector still withholds automatic correction -> HUMAN_REVIEW_REQUIRED.
    forced_low_rel = dict(claim)
    forced_low_rel["claim_class"] = "UNCITED_FACTUAL"
    forced_low_rel["final_verdict"] = "CONTRADICTED"
    forced_low_rel["verification_pass_1"] = {
        "processing_status": "COMPLETED",
        "verdict": "CONTRADICTED",
        "evidence_relevance": "LOW",
        "correction_suggestion": "estimated with 16.5% confidence",
        "mismatch_categories": ["NUMERICAL_MISMATCH"],
    }
    corrs = build_sentence_corrections([forced_low_rel])
    assert corrs[0]["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
    assert corrs[0]["suggested_corrected_sentence"] is None


def test_genuinely_relevant_numerical_mismatch_still_corrected():
    claim = {
        "atomic_claim_id": "AC000001",
        "atomic_claim_text": "Model X achieved 98% accuracy on 10,000 dermatology images.",
    }
    relevant_passage = {
        "text": "Model X achieved 92% accuracy on 10,000 dermatology images.",
        "source_title": "Model X Dermatology Benchmark",
        "page_number": 4,
        "availability_level": "FULL_TEXT",
    }
    res = verify_atomic_claim(claim, [relevant_passage], cache_role="cited_pass1")
    assert res["evidence_relevance"] == "HIGH"
    assert res["verdict"] == "CONTRADICTED"
    assert "NUMERICAL_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] and "92%" in res["correction_suggestion"]


def test_genuinely_supporting_evidence_remains_supported():
    claim = {
        "atomic_claim_id": "AC000002",
        "atomic_claim_text": "Model X achieved 92% accuracy on 10,000 dermatology images.",
    }
    relevant_passage = {
        "text": "Model X achieved 92% accuracy on 10,000 dermatology images.",
        "source_title": "Model X Dermatology Benchmark",
        "page_number": 4,
        "availability_level": "FULL_TEXT",
    }
    res = verify_atomic_claim(claim, [relevant_passage], cache_role="cited_pass1")
    assert res["evidence_relevance"] == "HIGH"
    assert res["verdict"] == "SUPPORTED"


def test_restructured_verified_ui_has_single_tabs_and_accurate_overview(tmp_path: Path, monkeypatch):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    sample = {
        "schema_version": "1.2",
        "document": {"original_filename": "clean_ui.pdf", "page_count": 5},
        "pages": [{"page_number": 1, "cleaned_text": "Example.", "original_text": "Example."}],
        "sentences": [{"sentence_id": "S1", "sentence": "Claim one.", "page_number": 1, "paragraph_id": "P1"}],
        "citations": [],
        "citation_bearing_sentences": [],
        "citation_to_reference_mappings": [],
        "unresolved_citations": [],
        "false_positive_citations": [],
        "publication_metadata": [],
        "uncertain_segments": [],
        "references": [{"reference_id": "1", "title": "Ref 1", "original_text": "[1] Ref 1."}],
        "warnings": [],
        "verification": {
            "schema_version": "2.0",
            "decomposition_source": "offline_heuristic_decomposer",
            "retrieval_backend": "bm25_tfidf",
            "nli_backend": "lexical_heuristic_nli",
            "summary": {
                "eligible_factual_claims": 2,
                "evaluated_claims": 2,
                "deferred_claims": 0,
                "supported_claims": 0,
                "contradicted_claims": 0,
                "insufficient_evidence_claims": 1,
                "conflicting_verification_claims": 1,
                "unavailable_sources": 0,
                "processing_failures": 0,
                "uncited_factual_claims": 2,
                "classification_uncertain_statements": 3,
                "excluded_non_factual_statements": 1,
            },
            "claims": [
                {
                    "atomic_claim_id": "AC1",
                    "claim_class": "UNCITED_FACTUAL",
                    "atomic_claim_text": "Example uncited factual claim.",
                    "original_sentence": "Example uncited factual claim.",
                    "page_number": 1,
                    "paragraph_id": "P1",
                    "attributed_citation_markers": [],
                    "attributed_reference_ids": [],
                    "attribution_status": "UNCITED",
                    "final_verdict": "CONFLICTING_VERIFICATION",
                    "verification_pass_1": {"processing_status": "COMPLETED", "verdict": "CONFLICTING_VERIFICATION", "evidence_relevance": "LOW"},
                },
                {
                    "atomic_claim_id": "AC2",
                    "claim_class": "UNCITED_FACTUAL",
                    "atomic_claim_text": "Another uncited claim.",
                    "original_sentence": "Another uncited claim.",
                    "page_number": 2,
                    "paragraph_id": "P2",
                    "attributed_citation_markers": [],
                    "attributed_reference_ids": [],
                    "attribution_status": "UNCITED",
                    "final_verdict": "INSUFFICIENT_EVIDENCE",
                    "verification_pass_1": {"processing_status": "COMPLETED", "verdict": "INSUFFICIENT_EVIDENCE", "evidence_relevance": "LOW"},
                },
            ],
            "citation_aggregations": [],
            "sentence_corrections": [],
            "warnings": [],
        },
    }
    (processed_dir / "clean_ui.json").write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(settings, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(settings, "PROCESSED_DIR", processed_dir)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception

    # Exactly 7 primary tabs — no duplicate Stage 2 tabs, no duplicate References tab!
    tab_labels = [t.label for t in app.tabs]
    assert len(tab_labels) == 7
    assert tab_labels == [
        "Overview",
        "Fix First (1)",
        "All Claims (2)",
        "Missing Citations (2)",
        "Suggested Improvements (0)",
        "References (0)",
        "Download Report",
    ]
    # Single download location (no duplicate Stage 2 "Download structured JSON")
    dl_labels = [getattr(b, "label", "") for b in app.get("download_button")]
    assert "Download structured JSON" not in dl_labels
    # Overview shows conflicting evidence & processing failures separately
    metric_labels = [m.label for m in app.metric]
    assert "Conflicting evidence" in metric_labels
    assert "Processing failures" in metric_labels
    assert "Source unavailable" in metric_labels
    assert "Manual review (uncertain)" in metric_labels
    # Missing Citations honestly explains extracted references with 0 recognized in-text citations
    assert any("no in-text citation markers were recognized" in w.value for w in app.warning)
