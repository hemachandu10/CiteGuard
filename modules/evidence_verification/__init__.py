"""Stage 6 & 7: NLI adapter, atomic verifier, selective dual verification, and aggregation."""

from modules.evidence_verification.aggregator import (
    aggregate_citation_verdicts,
    build_verification_summary,
)
from modules.evidence_verification.dual_verification import (
    needs_dual_verification,
    run_dual_verification,
)
from modules.evidence_verification.nli_adapter import NLIAdapter, predict_nli
from modules.evidence_verification.sentence_corrector import (
    CorrectionStatus,
    build_sentence_corrections,
)
from modules.evidence_verification.verifier import (
    verify_atomic_claim,
    verify_quote_in_source,
)

__all__ = [
    "CorrectionStatus",
    "NLIAdapter",
    "aggregate_citation_verdicts",
    "build_sentence_corrections",
    "build_verification_summary",
    "needs_dual_verification",
    "predict_nli",
    "run_dual_verification",
    "verify_atomic_claim",
    "verify_quote_in_source",
]
