"""Reproducible synthetic PDF fixtures & regression tests (no personal PDFs required)."""

from __future__ import annotations

import pymupdf

from modules.citation_extraction.extractor import extract_references
from modules.pdf_processing.pipeline import process_manuscript
from modules.pipeline import run_verification_pipeline


def _build_synthetic_manuscript_pdf() -> bytes:
    """Create a realistic 2-page synthetic manuscript PDF testing extraction,
    DOI lines inside bibliography, inline merged refs, and Appendix boundary."""
    doc = pymupdf.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 72), "Model X achieved 98% accuracy on 10,000 images [1].")
    p1.insert_text((72, 94), "Prior work reported 84% sensitivity in adults [2] and lower latency [3].")
    p1.insert_text((72, 116), "We believe this approach is very promising.")
    p1.insert_text((72, 138), "Exposure Z is associated with elevated blood pressure.")

    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((72, 72), "References")
    p2.insert_text((72, 92), "[1] Alpha, A. (2024). Evaluation of Model X on dermatology images.")
    p2.insert_text((72, 106), "doi:10.18653/v1/2024.example.1.")
    p2.insert_text((72, 122), "[2] Beta, B. (2023). Adult sensitivity study. Journal of Tests.")
    p2.insert_text((72, 136), "Proceedings of Testing, 2023. [3] Gamma, G. (2022). Latency benchmarks.")
    p2.insert_text((72, 170), "A Retrieval Depth Ablation")
    p2.insert_text((72, 192), "Table 1 shows accuracy 68.7 on depth 3 and 73.5 on depth 5.")

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_bibliography_doi_does_not_swallow_following_references():
    pdf_bytes = _build_synthetic_manuscript_pdf()
    s2 = process_manuscript(pdf_bytes, "synthetic_paper.pdf")
    ref_ids = {r["reference_id"] for r in s2["references"]}
    assert {"1", "2", "3"}.issubset(ref_ids)
    # Appendix heading stopped bibliography parsing (no fake '68' or '73' ref IDs)
    assert "68" not in ref_ids
    assert "73" not in ref_ids
    assert len(s2["citations"]) == 3
    assert all(c["mapping_status"] == "mapped" for c in s2["citations"])
    assert s2["unresolved_citations"] == []


def test_inline_merged_references_split_cleanly():
    paragraphs = [
        {"paragraph_id": "P1", "page_number": 2, "original_text": "References", "text": "References"},
        {
            "paragraph_id": "P2",
            "page_number": 2,
            "original_text": "[18] Asai, A. Self-RAG, 2023. [19] Thorne, J. FEVER dataset, 2018.",
            "text": "[18] Asai, A. Self-RAG, 2023. [19] Thorne, J. FEVER dataset, 2018.",
        },
        {
            "paragraph_id": "P3",
            "page_number": 2,
            "original_text": "A Retrieval Depth Ablation",
            "text": "A Retrieval Depth Ablation",
        },
        {
            "paragraph_id": "P4",
            "page_number": 2,
            "original_text": "51.0 accuracy and 43.0 macro F1.",
            "text": "51.0 accuracy and 43.0 macro F1.",
        },
    ]
    refs, body, warns = extract_references(paragraphs)
    assert [r["reference_id"] for r in refs] == ["18", "19"]
    assert len(body) == 2
    assert warns == []


def test_synthetic_pdf_full_traceability_pipeline():
    s2 = process_manuscript(_build_synthetic_manuscript_pdf(), "synthetic_trace.pdf")
    provided = {
        "1": {
            "title": "Evaluation of Model X",
            "pages": [{"page_number": 4, "text": "Model X achieved 92% accuracy on 10,000 images."}],
        },
        "2": {
            "title": "Adult sensitivity study",
            "pages": [{"page_number": 2, "text": "Sensitivity reached 84% in adult volunteers."}],
        },
    }
    ver = run_verification_pipeline(
        s2,
        provided_evidence_map=provided,
        enable_dual_verification=True,
    )
    assert ver["summary"]["cited_factual_claims"] >= 2
    assert ver["summary"]["contradicted_claims"] >= 1
    assert ver["summary"]["excluded_non_factual_statements"] >= 1
    for claim in ver["claims"]:
        tr = claim["traceability"]
        assert tr["sentence_id"] and tr["paragraph_id"] and tr["page_number"] in (1, 2)
        assert tr["atomic_claim_id"]
