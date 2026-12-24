"""Tests for Stage 3B atomic decomposition, citation attribution, and classification."""

from __future__ import annotations

from modules.claim_decomposition.attribution import attribute_citations_to_atomic_claims
from modules.claim_decomposition.classifier import (
    ClaimClass,
    classify_atomic_claim,
    classify_atomic_claims,
)
from modules.claim_decomposition.decomposer import decompose_sentence_offline, ensure_atomic_claims


def test_offline_decomposer_splits_compound_claim_preserving_numbers_and_citation():
    sentence = (
        "Model X achieved 98% accuracy on 10,000 images "
        "and performed effectively across all skin tones [12]."
    )
    parts = decompose_sentence_offline(sentence)
    assert len(parts) == 2
    assert "98%" in parts[0]
    assert "Model X" in parts[1]
    assert "all skin tones" in parts[1]
    assert "[12]" in parts[0] and "[12]" in parts[1]


def test_offline_decomposer_preserves_simple_claim():
    sentence = "Smoking causes lung cancer."
    assert decompose_sentence_offline(sentence) == [sentence]


def test_atomic_claim_citation_attribution_scopes_multiple_citations():
    sentence = (
        "Deep learning improved sensitivity to 95% [1], "
        "whereas traditional SVM reached 82% specificity [2]."
    )
    stage2 = {
        "citations": [
            {
                "associated_sentence_id": "S1",
                "citation_marker": "[1]",
                "reference_ids": ["1"],
                "mapped_reference_ids": ["1"],
                "mapping_status": "mapped",
            },
            {
                "associated_sentence_id": "S1",
                "citation_marker": "[2]",
                "reference_ids": ["2"],
                "mapped_reference_ids": ["2"],
                "mapping_status": "mapped",
            },
        ],
        "references": [
            {"reference_id": "1", "authors": "Alpha", "publication_year": "2022", "title": "DL Study", "doi": None, "original_text": "Alpha 2022"},
            {"reference_id": "2", "authors": "Beta", "publication_year": "2021", "title": "SVM Study", "doi": None, "original_text": "Beta 2021"},
        ],
    }
    atomic_claims = [
        {
            "atomic_claim_id": "AC1",
            "original_sentence_id": "S1",
            "original_sentence": sentence,
            "atomic_claim_text": "Deep learning improved sensitivity to 95%.",
            "page_number": 3,
            "paragraph_id": "P10",
            "original_citation_markers": ["[1]", "[2]"],
        },
        {
            "atomic_claim_id": "AC2",
            "original_sentence_id": "S1",
            "original_sentence": sentence,
            "atomic_claim_text": "Traditional SVM reached 82% specificity.",
            "page_number": 3,
            "paragraph_id": "P10",
            "original_citation_markers": ["[1]", "[2]"],
        },
    ]

    result = attribute_citations_to_atomic_claims(atomic_claims, stage2)
    assert result[0]["attributed_citation_markers"] == ["[1]"]
    assert result[0]["attributed_reference_ids"] == ["1"]
    assert result[0]["attribution_status"] == "INFERRED_SCOPED"
    assert result[1]["attributed_citation_markers"] == ["[2]"]
    assert result[1]["attributed_reference_ids"] == ["2"]
    assert result[1]["traceability"]["page_number"] == 3


def test_classifier_routes_cited_uncited_nonfactual_and_uncertain():
    cited = classify_atomic_claim({
        "atomic_claim_text": "Model X achieved 98% accuracy on 10,000 images.",
        "attributed_citation_markers": ["[12]"],
    })
    assert cited["claim_class"] == ClaimClass.CITED_FACTUAL.value
    assert cited["is_verifiable"] is True

    uncited = classify_atomic_claim({
        "atomic_claim_text": "The five-year survival rate is 93.5% in localized melanoma.",
        "attributed_citation_markers": [],
    })
    assert uncited["claim_class"] == ClaimClass.UNCITED_FACTUAL.value
    assert uncited["is_verifiable"] is True

    opinion = classify_atomic_claim({
        "atomic_claim_text": "We believe deep learning is the most promising approach.",
        "attributed_citation_markers": [],
    })
    assert opinion["claim_class"] == ClaimClass.NON_FACTUAL.value
    assert opinion["is_verifiable"] is False

    structure = classify_atomic_claim({
        "atomic_claim_text": "Section 3 presents the experimental design and evaluation metrics.",
        "attributed_citation_markers": [],
    })
    assert structure["claim_class"] == ClaimClass.NON_FACTUAL.value

    future = classify_atomic_claim({
        "atomic_claim_text": "In future work we will evaluate additional datasets.",
        "attributed_citation_markers": [],
    })
    assert future["claim_class"] == ClaimClass.NON_FACTUAL.value


def test_classifier_uses_llm_only_for_uncertain_claims():
    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def generate_json(self, sys_p, user_p):
            self.calls += 1
            return {
                "items": [{
                    "atomic_claim_id": "AC2",
                    "classification": "UNCITED_FACTUAL",
                    "reason": "Describes a factual property.",
                }]
            }

    llm = FakeLLM()
    claims = [
        {"atomic_claim_id": "AC1", "atomic_claim_text": "Accuracy improved by 12%.", "attributed_citation_markers": ["[1]"]},
        {"atomic_claim_id": "AC2", "atomic_claim_text": "Melanoma develops in pigment cells across the body.", "attributed_citation_markers": []},
    ]
    out = classify_atomic_claims(claims, llm=llm, use_llm_for_uncertain=True)
    assert out[0]["claim_class"] == ClaimClass.CITED_FACTUAL.value
    assert out[1]["claim_class"] == ClaimClass.UNCITED_FACTUAL.value
    assert out[1]["classification_source"] == "llm_assisted"
    assert llm.calls == 1


def test_ensure_atomic_claims_offline_fallback():
    stage2 = {
        "sentences": [
            {"sentence_id": "S1", "text": "Copyright 2024 by the authors.", "page_number": 1, "paragraph_id": "P1"},
            {"sentence_id": "S2", "text": "Drug A reduced mortality by 15% [1].", "page_number": 2, "paragraph_id": "P2"},
        ],
        "citations": [
            {"associated_sentence_id": "S2", "citation_marker": "[1]", "reference_ids": ["1"]},
        ],
        "publication_metadata": [],
        "document": {"metadata": {}},
    }
    claims, src = ensure_atomic_claims(stage2)
    assert src == "offline_heuristic_decomposer"
    assert len(claims) == 1
    assert claims[0]["original_sentence_id"] == "S2"
