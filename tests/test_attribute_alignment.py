"""Unit tests covering all 11 scientific mismatch categories (Slide 6) + paraphrases."""

from __future__ import annotations

import pytest

from modules.mismatch_detection.attribute_aligner import align_scientific_attributes
from modules.mismatch_detection.taxonomy import AtomicVerdict, MismatchCategory


@pytest.mark.parametrize(
    ("claim", "evidence", "expected_verdict", "expected_mismatch"),
    [
        (
            "Model X achieved 98% accuracy on 10,000 images.",
            "Model X achieved 92% accuracy on 10,000 images.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.NUMERICAL_MISMATCH.value,
        ),
        (
            "The vaccine showed strong efficacy in children.",
            "The vaccine was evaluated exclusively in adults.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.POPULATION_MISMATCH.value,
        ),
        (
            "The clinical trial enrolled 10,000 participants.",
            "The study included 1,000 participants.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.SAMPLE_SIZE_MISMATCH.value,
        ),
        (
            "Exposure X causes condition Y.",
            "Exposure X is associated with condition Y in observational data.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.CAUSAL_OVERSTATEMENT.value,
        ),
        (
            "The therapy improved survival.",
            "The therapy reduced symptoms.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.OUTCOME_MISMATCH.value,
        ),
        (
            "Drug A reduced tumor size.",
            "Drug B reduced tumor size.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.INTERVENTION_MISMATCH.value,
        ),
        (
            "The detector performed effectively across all skin types.",
            "Evaluation was limited to one specific skin type.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.SCOPE_MISMATCH.value,
        ),
        (
            "The treatment provides long-term effectiveness.",
            "The study evaluated only short-term effectiveness.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.TEMPORAL_MISMATCH.value,
        ),
        (
            "The model was validated in real-world testing.",
            "The model was evaluated in laboratory testing.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
        ),
        (
            "Feature selection increases performance.",
            "Feature selection decreases performance.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.DIRECTIONAL_MISMATCH.value,
        ),
        (
            "The treatment is effective.",
            "The treatment is effective only at a specific dosage.",
            AtomicVerdict.CONTRADICTED.value,
            MismatchCategory.MISSING_CONTEXT.value,
        ),
    ],
)
def test_all_11_mismatch_categories_detected(claim, evidence, expected_verdict, expected_mismatch):
    res = align_scientific_attributes(claim, evidence)
    assert res["suggested_verdict"] == expected_verdict
    assert expected_mismatch in res["mismatch_categories"]
    assert res["attribute_comparisons"]


def test_not_evaluated_scope_returns_insufficient_not_contradicted():
    res = align_scientific_attributes(
        "Model X performed effectively across all skin tones.",
        "Skin-tone performance was not evaluated in this study.",
    )
    assert res["suggested_verdict"] == AtomicVerdict.INSUFFICIENT_EVIDENCE.value
    assert MismatchCategory.SCOPE_MISMATCH.value in res["mismatch_categories"]


def test_paraphrase_matching_attributes_is_supported_without_false_mismatch():
    res = align_scientific_attributes(
        "Evaluation used 10,000 images and reached 92% accuracy.",
        "The model attained 92% accuracy when tested on 10,000 images.",
    )
    assert res["suggested_verdict"] == AtomicVerdict.SUPPORTED.value
    assert res["mismatch_categories"] == []


def test_correction_suggestion_replaces_wrong_value():
    res = align_scientific_attributes(
        "Model X achieved 98% accuracy on 10,000 images.",
        "Model X achieved 92% accuracy on 10,000 images.",
    )
    assert res["correction_suggestion"] is not None
    assert "92%" in res["correction_suggestion"]
    assert "98%" not in res["correction_suggestion"]


@pytest.mark.parametrize(
    ("claim", "evidence", "category_must_not_appear"),
    [
        (
            "Model X achieved 92% accuracy.",
            "The model reached 92% accuracy on validation data.",
            MismatchCategory.NUMERICAL_MISMATCH.value,
        ),
        (
            "The vaccine was effective in adults.",
            "Effectiveness was observed in adult volunteers.",
            MismatchCategory.POPULATION_MISMATCH.value,
        ),
        (
            "The trial enrolled 1,000 participants.",
            "A total of 1,000 participants completed the trial.",
            MismatchCategory.SAMPLE_SIZE_MISMATCH.value,
        ),
        (
            "Exposure X is associated with condition Y.",
            "Observational data found Exposure X correlated with condition Y.",
            MismatchCategory.CAUSAL_OVERSTATEMENT.value,
        ),
        (
            "The therapy improved survival.",
            "Overall survival improved in the treatment arm.",
            MismatchCategory.OUTCOME_MISMATCH.value,
        ),
        (
            "Drug A reduced tumor size.",
            "Tumor size decreased after treatment with Drug A.",
            MismatchCategory.INTERVENTION_MISMATCH.value,
        ),
        (
            "The detector worked on one specific skin type.",
            "Evaluation covered one specific skin type.",
            MismatchCategory.SCOPE_MISMATCH.value,
        ),
        (
            "The treatment provides long-term effectiveness.",
            "Long-term effectiveness was sustained across follow-up.",
            MismatchCategory.TEMPORAL_MISMATCH.value,
        ),
        (
            "The model was evaluated in laboratory testing.",
            "Experiments were performed under laboratory testing.",
            MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
        ),
        (
            "Feature selection increases performance.",
            "Performance improved after feature selection.",
            MismatchCategory.DIRECTIONAL_MISMATCH.value,
        ),
        (
            "The treatment is effective only at a specific dosage.",
            "Effectiveness holds only at a specific dosage.",
            MismatchCategory.MISSING_CONTEXT.value,
        ),
    ],
)
def test_all_11_mismatch_categories_negative_cases(claim, evidence, category_must_not_appear):
    res = align_scientific_attributes(claim, evidence)
    assert category_must_not_appear not in res["mismatch_categories"]
    assert res["suggested_verdict"] == AtomicVerdict.SUPPORTED.value
