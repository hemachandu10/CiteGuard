"""Reproducible benchmark loading, evaluation metrics, baselines, and ablations."""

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

__all__ = [
    "classification_metrics",
    "evaluate_claim_classification",
    "evaluate_mismatch_benchmark",
    "mismatch_detection_metrics",
    "recall_at_k",
    "verification_agreement_rate",
]
