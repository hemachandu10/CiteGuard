"""Regression tests for Stage 3A partial-processing metadata across all 4 reports."""

from __future__ import annotations

import json

from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def _base_doc(cp: dict | None, *, deferred: int = 0, llm_used: bool = False) -> dict:
    claims = [
        {
            "atomic_claim_id": "AC1",
            "claim_class": "CITED_FACTUAL",
            "atomic_claim_text": "Model X achieved 90% accuracy.",
            "original_sentence": "Model X achieved 90% accuracy [1].",
            "page_number": 1,
            "paragraph_id": "P1",
            "attributed_citation_markers": ["[1]"],
            "attributed_reference_ids": ["1"],
            "attribution_status": "INFERRED_SINGLE",
            "final_verdict": "SUPPORTED",
            "verification_pass_1": {
                "processing_status": "COMPLETED",
                "verdict": "SUPPORTED",
                "evidence_quote": "Model X achieved 90% accuracy.",
            },
        }
    ]
    for i in range(deferred):
        claims.append({
            "atomic_claim_id": f"AC_DEF_{i}",
            "claim_class": "CITED_FACTUAL",
            "atomic_claim_text": "Deferred factual claim.",
            "original_sentence": "Deferred factual claim [1].",
            "page_number": 2,
            "paragraph_id": "P2",
            "attributed_citation_markers": ["[1]"],
            "attributed_reference_ids": ["1"],
            "attribution_status": "INFERRED_SINGLE",
            "final_verdict": None,
            "deferred_by_limit": True,
            "verification_pass_1": {
                "processing_status": "NOT_EVALUATED",
                "explanation": "Paused due to provider limit.",
            },
        })
    return {
        "schema_version": "1.2",
        "document": {"original_filename": "meta_test.pdf", "page_count": 3},
        "sentences": [],
        "references": [],
        "warnings": [],
        "claim_processing": cp,
        "verification": {
            "schema_version": "2.0",
            "llm_actually_used": llm_used,
            "nli_backend": "lexical_heuristic_nli",
            "retrieval_backend": "bm25_tfidf",
            "summary": {},
            "claims": claims,
            "citation_aggregations": [],
            "sentence_corrections": [],
            "warnings": [],
        },
    }


def test_fully_completed_stage3a_and_verification():
    doc = _base_doc({
        "partial_processing": False,
        "sentences_attempted": 10,
        "sentences_successfully_analysed": 10,
        "sentences_failed": 0,
        "remaining_sentences": 0,
        "atomic_claim_count": 12,
        "llm_actually_used": True,
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    }, llm_used=True)
    j = json.loads(render_json_report(doc).decode("utf-8"))
    assert j["overall_analysis_complete"] is True
    assert j["claim_processing"]["partial_processing"] is False
    assert j["claim_processing"]["sentences_failed"] == 0
    assert j["verification"]["llm_actually_used"] is True
    assert j["verification"]["nli_backend"] == "lexical_heuristic_nli"
    assert j["verification"]["retrieval_backend"] == "bm25_tfidf"
    assert render_pdf_report(doc)[:4] == b"%PDF"


def test_partially_failed_stage3a_keeps_overall_incomplete_even_if_verification_finished():
    doc = _base_doc({
        "partial_processing": True,
        "sentences_attempted": 20,
        "sentences_successfully_analysed": 5,
        "sentences_failed": 15,
        "remaining_sentences": 15,
        "atomic_claim_count": 6,
        "llm_actually_used": True,
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    })
    j = json.loads(render_json_report(doc).decode("utf-8"))
    assert j["overall_analysis_complete"] is False
    assert j["verification"]["summary"]["complete"] is False
    assert j["claim_processing"]["partial_processing"] is True
    assert j["claim_processing"]["sentences_failed"] == 15
    assert j["claim_processing"]["sentences_attempted"] == 20
    assert j["claim_processing"]["sentences_successfully_analysed"] == 5

    md = render_markdown_report(doc)
    hr = render_html_report(doc)
    assert "Incomplete claim processing" in md
    assert "Stage 3A claim processing was incomplete" in hr
    assert render_pdf_report(doc)[:4] == b"%PDF"


def test_interrupted_verification_marks_overall_incomplete():
    doc = _base_doc(None, deferred=2)
    j = json.loads(render_json_report(doc).decode("utf-8"))
    assert j["overall_analysis_complete"] is False
    assert j["verification"]["summary"]["deferred_claims"] == 2


def test_fully_offline_processing_without_stage3a():
    doc = _base_doc(None, deferred=0, llm_used=False)
    j = json.loads(render_json_report(doc).decode("utf-8"))
    assert j["overall_analysis_complete"] is True
    assert j["claim_processing"] is None
    assert j["verification"]["llm_actually_used"] is False


def test_resumed_stage3a_that_completes_marks_overall_complete():
    doc = _base_doc({
        "partial_processing": False,
        "sentences_attempted": 20,
        "sentences_successfully_analysed": 20,
        "sentences_failed": 0,
        "remaining_sentences": 0,
        "atomic_claim_count": 20,
        "llm_actually_used": True,
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
    })
    j = json.loads(render_json_report(doc).decode("utf-8"))
    assert j["overall_analysis_complete"] is True
    assert j["claim_processing"]["claim_identification_complete"] is True
