"""Tests for synthetic pilot benchmarks, evaluation metrics, baselines, and ablations."""

from __future__ import annotations

from pathlib import Path

from modules.evaluation.baselines import (
    evaluate_claim_classification,
    evaluate_mismatch_benchmark,
)
from modules.evaluation.metrics import (
    classification_metrics,
    mismatch_detection_metrics,
    recall_at_k,
    verification_agreement_rate,
)

BENCH_DIR = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


def test_metrics_functions():
    cm = classification_metrics(["A", "A", "B", "B"], ["A", "B", "B", "B"])
    assert cm["accuracy"] == 0.75
    mm = mismatch_detection_metrics(["NUMERICAL_MISMATCH", None], [["NUMERICAL_MISMATCH"], []])
    assert mm["precision"] == 1.0
    assert mm["recall"] == 1.0
    assert mm["false_positive_rate"] == 0.0
    assert mm["category_accuracy"] == 1.0
    assert recall_at_k([{"d1", "d2"}], [["d1", "d3", "d4"]], k=2) == 0.5
    agr = verification_agreement_rate(["SUPPORTED", "CONTRADICTED"], ["SUPPORTED", "SUPPORTED"])
    assert agr["agreement_rate"] == 0.5
    assert agr["changed_verdict_rate"] == 0.5


def test_claim_classification_pilot_benchmark_loads_and_scores():
    res = evaluate_claim_classification(BENCH_DIR / "claim_classification_pilot.json")
    assert res["is_synthetic"] is True
    assert res["metrics"]["count"] == 30
    assert res["metrics"]["accuracy"] >= 0.85


def test_mismatch_benchmark_compares_baselines_and_ablations():
    res = evaluate_mismatch_benchmark(BENCH_DIR / "mismatch_benchmark_pilot.json")
    assert res["is_synthetic"] is True
    assert res["pair_count"] == 36
    assert "retrieval_plus_nli_baseline" in res["systems"]
    assert "citeguard_without_attribute_alignment" in res["systems"]
    assert "citeguard_without_dual_verification" in res["systems"]
    assert "full_citeguard" in res["systems"]

    full_mm = res["systems"]["full_citeguard"]["mismatch_metrics"]
    nli_mm = res["systems"]["retrieval_plus_nli_baseline"]["mismatch_metrics"]
    assert full_mm["category_accuracy"] > nli_mm["category_accuracy"]
    assert full_mm["f1"] >= 0.85


def test_benchmark_has_no_duplicate_ids_no_label_leakage_and_synthetic_flags():
    import json
    from unittest.mock import patch

    cc_data = json.loads((BENCH_DIR / "claim_classification_pilot.json").read_text(encoding="utf-8"))
    mm_data = json.loads((BENCH_DIR / "mismatch_benchmark_pilot.json").read_text(encoding="utf-8"))

    # Synthetic flags and unique IDs
    assert cc_data["is_synthetic"] is True
    assert all(item.get("is_synthetic") is True for item in cc_data["items"])
    cc_ids = [item["id"] for item in cc_data["items"]]
    assert len(cc_ids) == len(set(cc_ids))

    assert mm_data["is_synthetic"] is True
    assert all(item.get("is_synthetic") is True for item in mm_data["items"])
    mm_ids = [item["example_id"] for item in mm_data["items"]]
    assert len(mm_ids) == len(set(mm_ids))

    # Ensure evaluator passes ONLY claim text + evidence (no expected_* / gold_* fields) to verifier
    seen_claim_keys = []
    from modules.evaluation import baselines as bl

    orig_verify = bl.verify_atomic_claim

    def spy_verify(claim_obj, passages, **kwargs):
        seen_claim_keys.append(set(claim_obj.keys()))
        return orig_verify(claim_obj, passages, **kwargs)

    with patch.object(bl, "verify_atomic_claim", side_effect=spy_verify):
        bl.evaluate_mismatch_benchmark(BENCH_DIR / "mismatch_benchmark_pilot.json")

    assert seen_claim_keys
    forbidden = {"expected_verdict", "expected_mismatch_category", "gold_explanation", "expected_attributes", "original_claim"}
    for keys in seen_claim_keys:
        assert not (keys & forbidden), f"Label leakage detected in verifier input: {keys & forbidden}"
