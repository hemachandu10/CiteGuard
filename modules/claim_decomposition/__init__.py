"""Stage 3B: Atomic claim decomposition, attribution, and classification."""

from modules.claim_decomposition.attribution import (
    attribute_citations_to_atomic_claims,
)
from modules.claim_decomposition.classifier import (
    ClaimClass,
    classify_atomic_claim,
    classify_atomic_claims,
)
from modules.claim_decomposition.decomposer import (
    decompose_sentence_offline,
    ensure_atomic_claims,
)

__all__ = [
    "ClaimClass",
    "attribute_citations_to_atomic_claims",
    "classify_atomic_claim",
    "classify_atomic_claims",
    "decompose_sentence_offline",
    "ensure_atomic_claims",
]
