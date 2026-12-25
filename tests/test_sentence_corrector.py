"""Comprehensive tests for evidence-grounded sentence-level correction."""

from __future__ import annotations

import json

from modules.evidence_verification.sentence_corrector import (
    CorrectionStatus,
    build_sentence_corrections,
)
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def _claim(
    *,
    cid: str,
    sid: str,
    orig: str,
    text: str,
    verdict: str | None,
    proc_status: str = "COMPLETED",
    mismatches: list[str] | None = None,
    correction: str | None = None,
    quote: str = "",
    passage: str = "",
    markers: list[str] | None = None,
    ref_ids: list[str] | None = None,
    attr_status: str = "INFERRED_SINGLE",
    page: int = 2,
    para: str = "P3",
) -> dict:
    return {
        "atomic_claim_id": cid,
        "original_sentence_id": sid,
        "original_sentence": orig,
        "atomic_claim_text": text,
        "page_number": page,
        "paragraph_id": para,
        "claim_class": "CITED_FACTUAL",
        "attribution_status": attr_status,
        "attributed_citation_markers": markers if markers is not None else ["[12]"],
        "attributed_reference_ids": ref_ids if ref_ids is not None else ["12"],
        "final_verdict": verdict,
        "verification_pass_1": {
            "verdict": verdict,
            "processing_status": proc_status,
            "mismatch_categories": mismatches or [],
            "correction_suggestion": correction,
            "evidence_quote": quote,
            "evidence_passage": passage or quote,
            "evidence_source_title": "Test Source",
            "evidence_page": 4,
            "evidence_doi": "10.1000/test",
        },
    }


def test_example_a_single_contradicted_numerical_claim():
    orig = "Our model achieved 98% accuracy [12]."
    claims = [
        _claim(
            cid="AC1",
            sid="S1",
            orig=orig,
            text="Our model achieved 98% accuracy.",
            verdict="CONTRADICTED",
            mismatches=["NUMERICAL_MISMATCH"],
            correction="Our model achieved 92% accuracy.",
            quote="Our model achieved 92% accuracy.",
        )
    ]
    out = build_sentence_corrections(claims)
    assert len(out) == 1
    sc = out[0]
    assert sc["original_sentence"] == orig  # never mutated
    assert sc["correction_status"] == CorrectionStatus.CORRECTED.value
    assert sc["suggested_corrected_sentence"] == "Our model achieved 92% accuracy [12]."
    assert sc["mismatch_categories"] == ["NUMERICAL_MISMATCH"]
    assert sc["citation_markers"] == ["[12]"]
    assert sc["has_changes"] is True


def test_example_b_compound_sentence_multiple_atomic_claims():
    orig = "Our model achieved 98% accuracy and performed consistently across all skin tones [12]."
    claims = [
        _claim(
            cid="AC1",
            sid="S1",
            orig=orig,
            text="Our model achieved 98% accuracy.",
            verdict="CONTRADICTED",
            mismatches=["NUMERICAL_MISMATCH"],
            correction="Our model achieved 92% accuracy.",
            quote="Our model achieved 92% accuracy.",
        ),
        _claim(
            cid="AC2",
            sid="S1",
            orig=orig,
            text="Our model performed consistently across all skin tones.",
            verdict="INSUFFICIENT_EVIDENCE",
            mismatches=["SCOPE_MISMATCH"],
            correction=None,
            quote="Performance across all skin tones was not evaluated.",
        ),
    ]
    out = build_sentence_corrections(claims)
    sc = out[0]
    assert sc["correction_status"] == CorrectionStatus.PARTIALLY_CORRECTED.value
    assert "92% accuracy" in sc["suggested_corrected_sentence"]
    assert "not evaluated" in sc["suggested_corrected_sentence"].lower()
    assert "98%" not in sc["suggested_corrected_sentence"]
    assert sc["original_sentence"] == orig
    assert "[12]" in sc["suggested_corrected_sentence"]


def test_example_c_causal_overstatement_correction():
    orig = "Our intervention caused a significant improvement [3]."
    claims = [
        _claim(
            cid="AC1",
            sid="S2",
            orig=orig,
            text="Our intervention caused a significant improvement.",
            verdict="CONTRADICTED",
            mismatches=["CAUSAL_OVERSTATEMENT"],
            correction="Our intervention was associated with a significant improvement.",
            quote="The intervention was associated with an improvement.",
            markers=["[3]"],
            ref_ids=["3"],
        )
    ]
    out = build_sentence_corrections(claims)
    sc = out[0]
    assert sc["correction_status"] == CorrectionStatus.CORRECTED.value
    assert "was associated with" in sc["suggested_corrected_sentence"]
    assert "caused" not in sc["suggested_corrected_sentence"].lower()


def test_supported_claim_is_preserved_unchanged():
    orig = "Drug A reduced mortality by 15% in adults [1]."
    claims = [
        _claim(
            cid="AC1",
            sid="S3",
            orig=orig,
            text="Drug A reduced mortality by 15% in adults.",
            verdict="SUPPORTED",
            quote="Drug A reduced mortality by 15% in adults.",
            markers=["[1]"],
            ref_ids=["1"],
        )
    ]
    out = build_sentence_corrections(claims)
    sc = out[0]
    assert sc["correction_status"] == CorrectionStatus.NO_CORRECTION_AVAILABLE.value
    assert sc["suggested_corrected_sentence"] == orig
    assert sc["has_changes"] is False


def test_unsupported_population_without_deterministic_replacement_requests_human_review():
    orig = "The vaccine showed strong efficacy in children [4]."
    claims = [
        _claim(
            cid="AC1",
            sid="S4",
            orig=orig,
            text="The vaccine showed strong efficacy in children.",
            verdict="CONTRADICTED",
            mismatches=["POPULATION_MISMATCH"],
            correction=None,
            quote="The vaccine was evaluated exclusively in adults.",
            markers=["[4]"],
            ref_ids=["4"],
        )
    ]
    out = build_sentence_corrections(claims)
    assert out[0]["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
    assert out[0]["suggested_corrected_sentence"] is None


def test_insufficient_evidence_without_not_evaluated_quote_removed_conservatively():
    orig = "Model X achieved 92% accuracy and lowered hospital costs [5]."
    claims = [
        _claim(
            cid="AC1",
            sid="S5",
            orig=orig,
            text="Model X achieved 92% accuracy.",
            verdict="SUPPORTED",
            quote="Model X achieved 92% accuracy.",
            markers=["[5]"],
            ref_ids=["5"],
        ),
        _claim(
            cid="AC2",
            sid="S5",
            orig=orig,
            text="Model X lowered hospital costs.",
            verdict="INSUFFICIENT_EVIDENCE",
            quote="Model X was tested on an offline benchmark.",
            markers=["[5]"],
            ref_ids=["5"],
        ),
    ]
    out = build_sentence_corrections(claims)
    sc = out[0]
    assert sc["correction_status"] == CorrectionStatus.PARTIALLY_CORRECTED.value
    assert "hospital costs" not in sc["suggested_corrected_sentence"]
    assert sc["removed_or_unverified_claims"] == ["Model X lowered hospital costs."]


def test_source_unavailable_and_conflicting_verification():
    unavail = build_sentence_corrections([
        _claim(
            cid="AC1",
            sid="S6",
            orig="Treatment Y improved survival [99].",
            text="Treatment Y improved survival.",
            verdict=None,
            proc_status="SOURCE_UNAVAILABLE",
            markers=["[99]"],
            ref_ids=["99"],
        )
    ])
    assert unavail[0]["correction_status"] == CorrectionStatus.NO_CORRECTION_AVAILABLE.value
    assert unavail[0]["suggested_corrected_sentence"] is None

    conflict = build_sentence_corrections([
        _claim(
            cid="AC2",
            sid="S7",
            orig="Drug Z reduces blood pressure [7].",
            text="Drug Z reduces blood pressure.",
            verdict="CONFLICTING_VERIFICATION",
            markers=["[7]"],
            ref_ids=["7"],
        )
    ])
    assert conflict[0]["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
    assert conflict[0]["suggested_corrected_sentence"] is None


def test_ambiguous_citation_attribution_requests_human_review():
    claims = [
        _claim(
            cid="AC1",
            sid="S8",
            orig="Model X reached 98% accuracy [1] and 85% sensitivity [2].",
            text="Model X reached 98% accuracy.",
            verdict="CONTRADICTED",
            mismatches=["NUMERICAL_MISMATCH"],
            correction="Model X reached 92% accuracy.",
            attr_status="AMBIGUOUS",
            markers=["[1]", "[2]"],
            ref_ids=["1", "2"],
        )
    ]
    out = build_sentence_corrections(claims)
    assert out[0]["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value
    assert out[0]["suggested_corrected_sentence"] is None


def test_llm_correction_rejects_invented_numbers_citations_and_causal_overstatement():
    class _HallucinatingLLM:
        def __init__(self, reply: str):
            self.reply = reply

        def generate_json(self, sys_p, user_p):
            return {"corrected_sentence": self.reply}

    base_claims = [
        _claim(
            cid="AC1",
            sid="S9",
            orig="Model X achieved 98% accuracy [12].",
            text="Model X achieved 98% accuracy.",
            verdict="CONTRADICTED",
            mismatches=["NUMERICAL_MISMATCH"],
            correction="Model X achieved 92% accuracy.",
            quote="Model X achieved 92% accuracy.",
        )
    ]
    # Invented number 99.9%
    r_num = build_sentence_corrections(base_claims, llm=_HallucinatingLLM("Model X achieved 99.9% accuracy [12]."), use_llm_refinement=True)
    assert r_num[0]["llm_validation_rejected"] is True
    assert "92%" in r_num[0]["suggested_corrected_sentence"]

    # Invented citation [88]
    r_cite = build_sentence_corrections(base_claims, llm=_HallucinatingLLM("Model X achieved 92% accuracy [88]."), use_llm_refinement=True)
    assert r_cite[0]["llm_validation_rejected"] is True
    assert "[88]" not in r_cite[0]["suggested_corrected_sentence"]

    # Reintroduced causal overstatement
    causal_claims = [
        _claim(
            cid="AC2",
            sid="S10",
            orig="Our intervention caused an improvement [3].",
            text="Our intervention caused an improvement.",
            verdict="CONTRADICTED",
            mismatches=["CAUSAL_OVERSTATEMENT"],
            correction="Our intervention was associated with an improvement.",
            quote="The intervention was associated with an improvement.",
            markers=["[3]"],
            ref_ids=["3"],
        )
    ]
    r_causal = build_sentence_corrections(causal_claims, llm=_HallucinatingLLM("Our intervention caused an improvement [3]."), use_llm_refinement=True)
    assert r_causal[0]["llm_validation_rejected"] is True
    assert "associated with" in r_causal[0]["suggested_corrected_sentence"]

    # Valid LLM phrasing accepted
    r_ok = build_sentence_corrections(base_claims, llm=_HallucinatingLLM("Model X attained 92% accuracy [12]."), use_llm_refinement=True)
    assert r_ok[0]["llm_validation_rejected"] is False
    assert r_ok[0]["correction_method"] == "deterministic+llm_validated"
    assert r_ok[0]["suggested_corrected_sentence"] == "Model X attained 92% accuracy [12]."


def test_pipeline_and_all_four_reports_include_sentence_corrections():
    stage2 = {
        "document": {"original_filename": "corr_demo.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {
                "sentence_id": "S1",
                "text": "Our model achieved 98% accuracy and performed consistently across all skin tones [12].",
                "page_number": 2,
                "paragraph_id": "P3",
            }
        ],
        "citations": [
            {
                "associated_sentence_id": "S1",
                "citation_marker": "[12]",
                "reference_ids": ["12"],
                "mapped_reference_ids": ["12"],
                "mapping_status": "mapped",
            }
        ],
        "references": [
            {"reference_id": "12", "title": "Model Study", "original_text": "[12] Model Study (2024)."}
        ],
        "publication_metadata": [],
    }
    provided = {
        "12": {
            "title": "Model Study",
            "pages": [
                {
                    "page_number": 5,
                    "text": "Our model achieved 92% accuracy. Performance across all skin tones was not evaluated.",
                }
            ],
        }
    }
    ver = run_verification_pipeline(stage2, provided_evidence_map=provided, enable_dual_verification=False)
    assert "sentence_corrections" in ver
    assert len(ver["sentence_corrections"]) == 1
    sc = ver["sentence_corrections"][0]
    assert sc["correction_status"] == CorrectionStatus.PARTIALLY_CORRECTED.value
    assert "92% accuracy" in sc["suggested_corrected_sentence"]
    assert "not evaluated" in sc["suggested_corrected_sentence"].lower()

    full = {**stage2, "schema_version": "1.2", "verification": ver, "warnings": [], "unresolved_citations": [], "publication_metadata": []}
    j = json.loads(render_json_report(full).decode("utf-8"))
    assert j["verification"]["sentence_corrections"][0]["original_sentence_id"] == "S1"

    md = render_markdown_report(full)
    assert "Sentence-Level Suggested Corrections" in md
    assert "PARTIALLY_CORRECTED" in md
    assert "92% accuracy" in md

    html_doc = render_html_report(full)
    assert "Sentence-Level Suggested Corrections" in html_doc
    assert "PARTIALLY_CORRECTED" in html_doc

    pdf_bytes = render_pdf_report(full)
    assert pdf_bytes.startswith(b"%PDF")
