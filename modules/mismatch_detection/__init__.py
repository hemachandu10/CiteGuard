"""Stage 7: Scientific attribute extraction, alignment, and fine-grained mismatch detection."""

from modules.mismatch_detection.attribute_aligner import align_scientific_attributes
from modules.mismatch_detection.attribute_extractor import extract_scientific_attributes
from modules.mismatch_detection.taxonomy import (
    AtomicVerdict,
    CitationVerdict,
    MismatchCategory,
    ProcessingStatus,
)

__all__ = [
    "AtomicVerdict",
    "CitationVerdict",
    "MismatchCategory",
    "ProcessingStatus",
    "align_scientific_attributes",
    "extract_scientific_attributes",
]
