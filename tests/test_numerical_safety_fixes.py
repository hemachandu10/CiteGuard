"""Comprehensive regression tests for the five scientific numerical-safety fixes."""

from __future__ import annotations

from modules.evidence_verification.sentence_corrector import (
    CorrectionStatus,
    build_sentence_corrections,
)
from modules.evidence_verification.verifier import (
    assess_topical_relevance,
    verify_atomic_claim,
)


def _run_case(
    claim_text: str,
    evidence_text: str,
    *,
    original_sentence: str = "",
    title: str = "Source Study",
    cache_role: str = "cited_pass1",
):
    claim = {
        "atomic_claim_id": "AC_T",
        "original_sentence_id": "S_T",
        "original_sentence": original_sentence or claim_text,
        "atomic_claim_text": claim_text,
        "page_number": 1,
        "paragraph_id": "P1",
        "attributed_citation_markers": [] if cache_role == "uncited_pass1" else ["[1]"],
        "attributed_reference_ids": [] if cache_role == "uncited_pass1" else ["1"],
        "attribution_status": "UNCITED" if cache_role == "uncited_pass1" else "INFERRED_SINGLE",
    }
    res = verify_atomic_claim(
        claim,
        [{"text": evidence_text, "source_title": title, "page_number": 1}],
        cache_role=cache_role,
    )
    rec = dict(claim)
    rec["claim_class"] = "UNCITED_FACTUAL" if cache_role == "uncited_pass1" else "CITED_FACTUAL"
    rec["final_verdict"] = res["verdict"]
    rec["verification_pass_1"] = res
    corr = build_sentence_corrections([rec])[0]
    return res, corr


def test_short_fragment_two_token_overlap_cannot_score_high_ac000063():
    claim_text = "estimated with 95% confidence that between 0.6% and 6.8% of the full corpus could be reproduced."
    original_sentence = (
        "Applying a structured survey instrument to 360 of the 1,989 articles published in six "
        "hydrology and water resources journals estimated with 95% confidence that between 0.6% "
        "and 6.8% of the full corpus could be reproduced."
    )
    cardiology_title = (
        "Evolution of Risk Stratification and Prognostic Prediction in Coronary Revascularization "
        "for Acute Coronary Syndromes: A Changepoint-Enhanced Science-Mapping Study."
    )
    cardiology_abstract = (
        "Co-occurrence and metadata completeness were analyzed with Bibliometrix and Python. "
        "The full corpus was reproduced with 16.5% and 6.9% event rates."
    )

    rel = assess_topical_relevance(
        claim_text,
        cardiology_abstract,
        source_title=cardiology_title,
        original_sentence=original_sentence,
    )
    assert rel["level"] == "LOW"

    res, corr = _run_case(
        claim_text,
        cardiology_abstract,
        original_sentence=original_sentence,
        title=cardiology_title,
        cache_role="uncited_pass1",
    )
    assert res["evidence_relevance"] == "LOW"
    assert res["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_same_population_different_outcome_withholds_numerical_swap():
    res, corr = _run_case(
        "In diabetic adults, Drug A reduced mortality by 25%.",
        "In diabetic adults, Drug A reduced blood pressure by 12%.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "OUTCOME_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_different_populations_identical_outcome_withholds_numerical_swap():
    res, corr = _run_case(
        "In children, Therapy B improved recovery by 40%.",
        "In elderly adults, Therapy B improved recovery by 18%.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "POPULATION_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_different_experimental_conditions_withholds_numerical_swap():
    res, corr = _run_case(
        "Under indoor low-light conditions, Model X achieved 95% accuracy.",
        "Under bright outdoor daylight conditions, Model X achieved 82% accuracy.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "EXPERIMENTAL_CONDITION_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_confidence_interval_mismatch_never_mixes_point_estimate_into_bounds():
    res, corr = _run_case(
        "The treatment effect was 15% (95% CI: 10% to 20%).",
        "The treatment effect was 15% (95% CI: 5% to 28%).",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert any(c["attribute"] == "confidence_interval" for c in res["attribute_comparisons"])
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_different_confidence_levels_flagged_and_not_auto_rewritten():
    res, corr = _run_case(
        "The rate was 15% (95% CI: 10% to 20%).",
        "The rate was 15% (90% CI: 10% to 20%).",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_different_observation_periods_withholds_numerical_swap():
    res, corr = _run_case(
        "Over 10 years, renewable adoption grew by 35%.",
        "Over 2 years, renewable adoption grew by 12%.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "TEMPORAL_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.HUMAN_REVIEW_REQUIRED.value


def test_sample_size_mismatch_still_safely_corrected_when_context_matches():
    res, corr = _run_case(
        "The trial enrolled 5,000 patients across 10 clinics.",
        "The trial enrolled 500 patients across 10 clinics.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "SAMPLE_SIZE_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] and "500" in res["correction_suggestion"]
    assert corr["correction_status"] == CorrectionStatus.CORRECTED.value


def test_genuinely_relevant_numerical_mismatch_still_safely_corrected():
    res, corr = _run_case(
        "Model X achieved 98% accuracy on 10,000 dermatology images.",
        "Model X achieved 92% accuracy on 10,000 dermatology images.",
    )
    assert res["verdict"] == "CONTRADICTED"
    assert "NUMERICAL_MISMATCH" in res["mismatch_categories"]
    assert res["correction_suggestion"] and "92%" in res["correction_suggestion"]
    assert corr["correction_status"] == CorrectionStatus.CORRECTED.value


def test_supporting_evidence_remains_unchanged():
    res, corr = _run_case(
        "Model X achieved 92% accuracy on 10,000 dermatology images.",
        "Model X achieved 92% accuracy on 10,000 dermatology images.",
    )
    assert res["verdict"] == "SUPPORTED"
    assert res["correction_suggestion"] is None
    assert corr["correction_status"] == CorrectionStatus.NO_CORRECTION_AVAILABLE.value
