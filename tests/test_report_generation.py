"""Tests for downloadable JSON, Markdown, HTML, and PDF reports."""

from __future__ import annotations

import json

from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def _sample_verified_result():
    return {
        "schema_version": "1.2",
        "source_sha256": "abc123",
        "document": {"original_filename": "demo.pdf", "page_count": 3},
        "sentences": [{"sentence_id": "S1"}],
        "references": [{"reference_id": "12"}],
        "citations": [{"citation_marker": "[12]", "mapping_status": "mapped"}],
        "unresolved_citations": [],
        "publication_metadata": [],
        "warnings": [],
        "verification": {
            "schema_version": "2.0",
            "decomposition_source": "offline_heuristic_decomposer",
            "retrieval_backend": "bm25_tfidf",
            "nli_backend": "lexical_heuristic_nli",
            "llm_provider": None,
            "llm_model": None,
            "summary": {
                "total_extracted_sentences": 1,
                "total_atomic_claims": 1,
                "cited_factual_claims": 1,
                "uncited_factual_claims": 0,
                "excluded_non_factual_statements": 0,
                "classification_uncertain_statements": 0,
                "supported_claims": 0,
                "contradicted_claims": 1,
                "insufficient_evidence_claims": 0,
                "conflicting_verification_claims": 0,
                "partially_supported_citations": 0,
                "unavailable_sources": 0,
                "processing_failures": 0,
            },
            "claims": [
                {
                    "atomic_claim_id": "AC000001",
                    "claim_class": "CITED_FACTUAL",
                    "atomic_claim_text": "Model X achieved 98% accuracy.",
                    "original_sentence": "Model X achieved 98% accuracy [12].",
                    "page_number": 2,
                    "paragraph_id": "P3",
                    "attributed_citation_markers": ["[12]"],
                    "attributed_reference_ids": ["12"],
                    "attribution_status": "INFERRED_SINGLE",
                    "final_verdict": "CONTRADICTED",
                    "verification_pass_1": {
                        "processing_status": "COMPLETED",
                        "availability_level": "FULL_TEXT",
                        "evidence_source_title": "Model X Study",
                        "evidence_doi": "10.1000/test",
                        "evidence_page": 4,
                        "evidence_quote": "Model X achieved 92% accuracy.",
                        "quote_verified_in_source": True,
                        "mismatch_categories": ["NUMERICAL_MISMATCH"],
                        "attribute_comparisons": [
                            {
                                "attribute": "numerical_value",
                                "claim_value": "98%",
                                "evidence_value": "92%",
                                "status": "MISMATCH",
                                "note": "98% vs 92%.",
                            }
                        ],
                        "explanation": "Numerical mismatch detected.",
                        "correction_suggestion": "Model X achieved 92% accuracy.",
                    },
                    "dual_verification": None,
                    "recommended_sources": [],
                }
            ],
            "citation_aggregations": [
                {
                    "citation_marker": "[12]",
                    "reference_ids": ["12"],
                    "atomic_claim_count": 1,
                    "completed_claim_count": 1,
                    "unavailable_claim_count": 0,
                    "citation_verdict": "CONTRADICTED",
                    "processing_status": "COMPLETED",
                    "mismatch_categories": ["NUMERICAL_MISMATCH"],
                }
            ],
            "warnings": [],
        },
    }


def test_all_four_report_formats_render_cleanly():
    res = _sample_verified_result()

    raw_json = render_json_report(res)
    parsed = json.loads(raw_json.decode("utf-8"))
    assert parsed["verification"]["claims"][0]["atomic_claim_id"] == "AC000001"

    md = render_markdown_report(res)
    assert "CiteGuard — Manuscript Verification Report" in md
    assert "NUMERICAL_MISMATCH" in md
    assert "92% accuracy" in md

    html_doc = render_html_report(res)
    assert "<!DOCTYPE html>" in html_doc
    assert "CONTRADICTED" in html_doc

    pdf_bytes = render_pdf_report(res)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_json_export_sanitizes_local_windows_paths_and_preserves_http_urls():
    res = _sample_verified_result()
    res["document"]["stored_path"] = r"C:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main\data\uploads\demo_abc123.pdf"
    res["output_json_path"] = r"C:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main\data\processed\demo_abc123.json"
    res["verification"]["claims"][0]["verification_pass_1"]["evidence_url"] = "https://gptzero.me/news/neurips"
    res["verification"]["claims"][0]["verification_pass_1"]["evidence_authors"] = "Nazar Shmatko"
    res["verification"]["claims"][0]["verification_pass_1"]["evidence_publication_date"] = "2026-01-21"
    res["verification"]["llm_actually_used"] = False
    res["verification"]["configured_llm_provider"] = "openai"
    res["verification"]["configured_llm_model"] = "openai/gpt-oss-20b"

    parsed = json.loads(render_json_report(res).decode("utf-8"))
    assert parsed["document"]["stored_path"] == "demo_abc123.pdf"
    assert parsed["output_json_path"] == "demo_abc123.json"
    assert parsed["verification"]["claims"][0]["verification_pass_1"]["evidence_url"] == "https://gptzero.me/news/neurips"
    # Original in-memory dict must not be mutated
    assert res["document"]["stored_path"].startswith("C:\\Users\\")

    md = render_markdown_report(res)
    assert "https://gptzero.me/news/neurips" in md
    assert "Nazar Shmatko" in md
    assert "2026-01-21" in md
    assert "LLM actually used:" in md
    assert "Configured LLM (not necessarily called):" in md
