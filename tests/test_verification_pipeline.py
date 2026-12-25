"""End-to-end tests for verifier, dual verification, citation aggregation, and full pipeline."""

from __future__ import annotations

from modules.evidence_verification.aggregator import aggregate_citation_verdicts
from modules.evidence_verification.dual_verification import (
    needs_dual_verification,
    run_dual_verification,
)
from modules.evidence_verification.verifier import (
    verify_atomic_claim,
    verify_quote_in_source,
)
from modules.mismatch_detection.taxonomy import (
    AtomicVerdict,
    CitationVerdict,
    MismatchCategory,
    ProcessingStatus,
)
from modules.pipeline import run_verification_pipeline


def test_quote_verification_exact_and_whitespace_normalized():
    src = "Model X achieved   92% accuracy on 10,000 images in laboratory testing."
    ok1, _, _ = verify_quote_in_source("92% accuracy on 10,000 images", src)
    ok2, _, _ = verify_quote_in_source("Model X achieved 92% accuracy", src)
    ok3, _, _ = verify_quote_in_source("completely fabricated quote", src)
    assert ok1 is True
    assert ok2 is True
    assert ok3 is False


def test_unavailable_source_never_marked_contradicted():
    res = verify_atomic_claim(
        {"atomic_claim_text": "Model X achieved 98% accuracy."},
        [],
        unavailable_status=ProcessingStatus.SOURCE_UNAVAILABLE.value,
        unavailable_reason="PDF unreachable",
    )
    assert res["verdict"] is None
    assert res["processing_status"] == ProcessingStatus.SOURCE_UNAVAILABLE.value


def test_dual_verification_preserves_both_passes_and_disagreement():
    claim = {"atomic_claim_text": "Model X achieved 98% accuracy on 10,000 images."}
    p1 = verify_atomic_claim(
        claim,
        [{"text": "Model X achieved 92% accuracy on 10,000 images.", "page_number": 4, "chunk_id": "C1"}],
    )
    assert needs_dual_verification(p1) is True
    assert p1["verdict"] == AtomicVerdict.CONTRADICTED.value

    dual = run_dual_verification(
        claim,
        p1,
        secondary_passages=[
            {"text": "In follow-up testing, Model X achieved 98% accuracy on 10,000 images.", "page_number": 2, "chunk_id": "C2"}
        ],
    )
    assert dual["triggered"] is True
    assert dual["agreement_status"] == "DISAGREE"
    assert dual["evidence_independence"] == "independent_external_source"
    assert dual["final_verdict"] == "CONFLICTING_VERIFICATION"
    assert dual["second_result"]["verdict"] == AtomicVerdict.SUPPORTED.value
    # First pass result is untouched
    assert p1["verdict"] == AtomicVerdict.CONTRADICTED.value


def test_slide5_worked_example_end_to_end():
    """Verify the illustrative compound example from CiteGuard_DRC Review.pptx Slide 5."""
    sentence = (
        "Model X achieved 98% accuracy on 10,000 images "
        "and performed effectively across all skin tones [12]."
    )
    stage2 = {
        "document": {"original_filename": "demo.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {
                "sentence_id": "S1",
                "text": sentence,
                "page_number": 2,
                "paragraph_id": "P3",
            },
            {
                "sentence_id": "S2",
                "text": "We believe deep learning is the most promising approach.",
                "page_number": 2,
                "paragraph_id": "P4",
            },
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
            {
                "reference_id": "12",
                "authors": "Example Author",
                "publication_year": "2024",
                "title": "Model X Dermatology Study",
                "doi": None,
                "original_text": "[12] Example Author (2024). Model X Dermatology Study.",
            }
        ],
        "publication_metadata": [],
    }
    provided = {
        "12": {
            "title": "Model X Dermatology Study",
            "pages": [
                {
                    "page_number": 5,
                    "text": (
                        "Model X achieved 92% accuracy on 10,000 images. "
                        "Skin-tone performance was not evaluated in this study."
                    ),
                }
            ],
        }
    }

    out = run_verification_pipeline(
        stage2,
        provided_evidence_map=provided,
        enable_dual_verification=False,
    )
    assert out["schema_version"] == "2.0"
    summary = out["summary"]
    assert summary["excluded_non_factual_statements"] == 1
    assert summary["cited_factual_claims"] >= 2

    # Check individual atomic results
    claims = [c for c in out["claims"] if c["claim_class"] == "CITED_FACTUAL"]
    verdicts = {c["atomic_claim_text"]: c["final_verdict"] for c in claims}
    assert any(v == AtomicVerdict.CONTRADICTED.value for v in verdicts.values())
    assert any(v == AtomicVerdict.INSUFFICIENT_EVIDENCE.value for v in verdicts.values())

    # Citation-level aggregation should be PARTIALLY_SUPPORTED
    assert len(out["citation_aggregations"]) == 1
    agg = out["citation_aggregations"][0]
    assert agg["citation_marker"] == "[12]"
    assert agg["citation_verdict"] == CitationVerdict.PARTIALLY_SUPPORTED.value
    assert MismatchCategory.NUMERICAL_MISMATCH.value in agg["mismatch_categories"]
    assert MismatchCategory.SCOPE_MISMATCH.value in agg["mismatch_categories"]


def test_citation_aggregation_excludes_unavailable_from_contradiction():
    claims = [
        {
            "atomic_claim_id": "AC1",
            "claim_class": "CITED_FACTUAL",
            "attributed_citation_markers": ["[5]"],
            "attributed_reference_ids": ["5"],
            "verification_pass_1": {"processing_status": ProcessingStatus.SOURCE_UNAVAILABLE.value},
            "dual_verification": None,
            "final_verdict": None,
        }
    ]
    aggs = aggregate_citation_verdicts(claims)
    assert aggs[0]["citation_verdict"] is None
    assert aggs[0]["processing_status"] == ProcessingStatus.SOURCE_UNAVAILABLE.value


def test_available_paper_with_no_matching_passage_is_insufficient_not_unavailable():
    stage2 = {
        "document": {"original_filename": "x.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {"sentence_id": "S1", "text": "Quantum entanglement boosts cryptographic entropy [1].", "page_number": 1, "paragraph_id": "P1"}
        ],
        "citations": [
            {"associated_sentence_id": "S1", "citation_marker": "[1]", "reference_ids": ["1"], "mapped_reference_ids": ["1"], "mapping_status": "mapped"}
        ],
        "references": [{"reference_id": "1", "title": "Botany Paper", "original_text": "[1] Botany Paper"}],
        "publication_metadata": [],
    }
    out = run_verification_pipeline(
        stage2,
        provided_evidence_map={
            "1": {"title": "Botany Paper", "pages": [{"page_number": 1, "text": "Chlorophyll absorbs red light during photosynthesis."}]}
        },
        enable_dual_verification=False,
    )
    claim = out["claims"][0]
    assert claim["verification_pass_1"]["processing_status"] == ProcessingStatus.COMPLETED.value
    assert claim["final_verdict"] == AtomicVerdict.INSUFFICIENT_EVIDENCE.value
    assert out["summary"]["unavailable_sources"] == 0
    assert out["summary"]["insufficient_evidence_claims"] == 1


def test_configured_llm_not_reported_as_used_when_verification_runs_offline():
    class _UnusedLLM:
        provider = "openai"
        model = "openai/gpt-oss-20b"
        last_used_provider = "openai"
        last_used_model = "openai/gpt-oss-20b"

        def generate_json(self, sys_p, user_p):
            raise RuntimeError("No API key configured")

    stage2 = {
        "document": {"original_filename": "x.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {"sentence_id": "S1", "text": "Model X achieved 98% accuracy [1].", "page_number": 1, "paragraph_id": "P1"}
        ],
        "citations": [
            {"associated_sentence_id": "S1", "citation_marker": "[1]", "reference_ids": ["1"], "mapped_reference_ids": ["1"], "mapping_status": "mapped"}
        ],
        "references": [{"reference_id": "1", "title": "Model X", "original_text": "[1] Model X"}],
        "publication_metadata": [],
    }
    out = run_verification_pipeline(
        stage2,
        llm=_UnusedLLM(),
        provided_evidence_map={
            "1": {"title": "Model X", "pages": [{"page_number": 1, "text": "Model X achieved 92% accuracy."}]}
        },
        enable_dual_verification=False,
    )
    assert out["configured_llm_provider"] == "openai"
    assert out["configured_llm_model"] == "openai/gpt-oss-20b"
    assert out["llm_actually_used"] is False
    assert out["llm_provider"] is None
    assert out["llm_model"] is None
    assert "lexical_heuristic_nli+attribute_alignment" in out["verification_backends_used"]
