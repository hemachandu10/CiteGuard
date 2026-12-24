"""Build the Stage 2 structured manuscript output."""

from __future__ import annotations

from typing import Any

from modules.citation_extraction.extractor import (
    build_citation_data,
    extract_references,
)
from modules.pdf_processing.processor import extract_pdf

SCHEMA_VERSION = "1.2"


def process_manuscript(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    """Extract a PDF and assemble body text, bibliography, and citation mappings."""
    result = extract_pdf(pdf_bytes, filename)
    extracted_paragraphs = result["paragraphs"]
    references, body_paragraphs, reference_warnings = extract_references(
        extracted_paragraphs
    )
    body_block_ids = {paragraph["block_id"] for paragraph in body_paragraphs}
    extracted_block_ids = {paragraph["block_id"] for paragraph in extracted_paragraphs}
    reference_block_ids = extracted_block_ids - body_block_ids
    for segment in result["segments"]:
        if (
            segment["segment_category"] in ("scientific_content", "uncertain")
            and segment["block_id"] in reference_block_ids
        ):
            segment["segment_category"] = "bibliography"
            segment["classification_reason"] = (
                "Located in the bibliography section separated from manuscript text."
            )
    result["publication_metadata"] = [
        segment
        for segment in result["segments"]
        if segment["segment_category"]
        not in ("scientific_content", "uncertain", "bibliography")
    ]
    result["uncertain_segments"] = [
        segment
        for segment in result["segments"]
        if segment["segment_category"] == "uncertain"
    ]
    for reference in references:
        reference["segment_category"] = "bibliography"
    sentence_data = build_citation_data(body_paragraphs, references)

    result["schema_version"] = SCHEMA_VERSION
    result["paragraphs"] = body_paragraphs
    result["sentences"] = sentence_data["sentences"]
    result["citation_bearing_sentences"] = sentence_data[
        "citation_bearing_sentences"
    ]
    result["citations"] = sentence_data["citations"]
    result["references"] = references
    result["citation_to_reference_mappings"] = sentence_data[
        "citation_to_reference_mappings"
    ]
    result["unresolved_citations"] = sentence_data["unresolved_citations"]
    result["false_positive_citations"] = sentence_data["false_positive_citations"]
    result["warnings"].extend(reference_warnings)
    result["warnings"].extend(sentence_data["warnings"])
    return result
