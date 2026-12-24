"""CLI runner for reproducible CiteGuard benchmark evaluations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import BENCHMARKS_DIR, EVALUATION_DIR
from modules.evaluation.baselines import (
    evaluate_claim_classification,
    evaluate_mismatch_benchmark,
)


def main() -> None:
    cc_path = BENCHMARKS_DIR / "claim_classification_pilot.json"
    mm_path = BENCHMARKS_DIR / "mismatch_benchmark_pilot.json"

    cc_res = evaluate_claim_classification(cc_path)
    mm_res = evaluate_mismatch_benchmark(mm_path)

    payload = {
        "notice": "All pilot benchmark numbers below are from SYNTHETIC pilot datasets and must NOT be presented as real scientific corpus accuracy.",
        "claim_classification_pilot": cc_res,
        "fine_grained_mismatch_pilot": mm_res,
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVALUATION_DIR / "latest_evaluation.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved evaluation results to: {out_path}")
    print("\n--- Claim Classification Pilot (30 SYNTHETIC items) ---")
    print(json.dumps(cc_res["metrics"], indent=2))
    print("\n--- Fine-Grained Mismatch Pilot (36 SYNTHETIC pairs) ---")
    for name, stats in mm_res["systems"].items():
        vm = stats["verdict_metrics"]
        mm = stats["mismatch_metrics"]
        print(
            f"{name}: acc={vm['accuracy']:.3f}, macro_f1={vm['macro_f1']:.3f}, "
            f"mm_P={mm['precision']:.3f}, mm_R={mm['recall']:.3f}, mm_F1={mm['f1']:.3f}, "
            f"mm_cat_acc={mm['category_accuracy']:.3f}, FPR={mm['false_positive_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
