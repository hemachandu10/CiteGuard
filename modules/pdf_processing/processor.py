"""Validate scientific PDFs and extract traceable page and text-block data."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

from utils.logger import get_logger

logger = get_logger(__name__)

METADATA_LABELS = (
    (
        "recommended_citation",
        re.compile(
            r"^\s*(?:"
            r"(?:recommended|suggested)\s+citation\b|"
            r"how\s+to\s+cite(?:\s+this\s+(?:article|manuscript))?\b|"
            r"to\s+cite\s+(?:this\s+)?(?:article|manuscript)\b|"
            r"citation\s*:\s*|"
            r"citation\s+(?=[A-Z][\w'’-]+(?:\s+[A-Z]{1,4}\b|,))|"
            r"citation\s*$"
            r")",
            re.IGNORECASE,
        ),
        "Publisher-provided recommended citation label.",
    ),
    (
        "copyright_and_licensing",
        re.compile(
            r"^\s*(?:copyright\b|©|this\s+(?:article|work)\s+is\s+"
            r"(?:open[- ]access|licensed)|creative\s+commons\b|"
            r"open[- ]access\s+article\b)",
            re.IGNORECASE,
        ),
        "Copyright or reuse-license notice.",
    ),
    (
        "correspondence",
        re.compile(
            r"^\s*(?:\*?\s*correspond(?:ence|ing\s+author)\b|"
            r"email\s*[:=])",
            re.IGNORECASE,
        ),
        "Correspondence or contact information label.",
    ),
    (
        "publication_dates",
        re.compile(
            r"^\s*(?:received|revised|accepted|published(?:\s+online)?|"
            r"available\s+online|first\s+published)\s*[:\d]",
            re.IGNORECASE,
        ),
        "Publisher workflow or publication date label.",
    ),
    (
        "editor_and_reviewer_information",
        re.compile(
            r"^\s*(?:academic\s+editor|edited\s+by|editor(?:ial)?|"
            r"reviewed\s+by|reviewers?)"
            r"\s*:?(?:\s+|$)",
            re.IGNORECASE,
        ),
        "Journal editor or reviewer attribution label.",
    ),
    (
        "author_affiliations",
        re.compile(
            r"^\s*(?:affiliations?\s*:?\s*|"
            r"\d+\s*(?:[A-Z][\w'’-]+\s+){0,3}"
            r"(?:department|faculty|school|college|institute|university|"
            r"hospital|laboratory|centre|center|clinic|division|research)\b)",
            re.IGNORECASE,
        ),
        "Formal author-affiliation heading or numbered institution.",
    ),
    (
        "journal_publication_details",
        re.compile(
            r"^\s*(?:"
            r"(?:doi|volume|issue)\b\s*[:.]?\s*|"
            r"article\s+(?:number|id)\b\s*[:.]?\s*|"
            r"specialty\s+section\b\s*[:.]?\s*|"
            r"published\s+in\b\s*[:.]?\s*|"
            r"type\b\s*[:.]?\s*|"
            r"journal\s*:\s*|"
            r"front\.\s+\w+|review\s+published\s*:|"
            r"open\s+access\s*$"
            r")",
            re.IGNORECASE,
        ),
        "Journal, DOI, article-type, or publication details.",
    ),
)

DECLARATION_LABELS = (
    (
        "acknowledgements",
        re.compile(r"^\s*acknowledg(?:e)?ments?\s*:?\s*", re.IGNORECASE),
    ),
    (
        "funding_declaration",
        re.compile(r"^\s*(?:funding|funding\s+statement)\s*:?\s*", re.IGNORECASE),
    ),
    (
        "conflict_of_interest_declaration",
        re.compile(
            r"^\s*(?:conflicts?\s+of\s+interest|"
            r"declaration\s+of\s+(?:competing|conflicting)\s+interest)"
            r"s?\s*:?\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "ethics_and_approval_declaration",
        re.compile(
            r"^\s*(?:institutional\s+review\s+board|ethics?\s+statement|"
            r"ethical\s+approval)\b\s*:?\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "informed_consent_declaration",
        re.compile(
            r"^\s*informed\s+consent(?:\s+statement)?\b\s*:?\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "data_availability_declaration",
        re.compile(
            r"^\s*data\s+availability(?:\s+statement)?\b\s*:?\s*",
            re.IGNORECASE,
        ),
    ),
)

SECTION_BOUNDARY = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s+)?"
    r"(?:abstract|keywords?|introduction|background|related\s+work|"
    r"literature\s+review|materials?\s+and\s+methods?|methods?|"
    r"methodology|results?|discussion|conclusions?|references|"
    r"bibliography|appendix|appendices|supplementary\s+material|"
    r"acknowledg(?:e)?ments?|funding|conflicts?\s+of\s+interest|"
    r"ethics\s+statement|data\s+availability)\s*:?\s*$",
    re.IGNORECASE,
)

METADATA_HINT = re.compile(
    r"\b(?:affiliation|correspondence|received|accepted|published|"
    r"copyright|creative commons|reviewed by|edited by)\b",
    re.IGNORECASE,
)

LICENSE_CONTINUATION = re.compile(
    r"\b(?:copyright|creative\s+commons|cc\s+by|license|licence|"
    r"creativecommons\.org)\b",
    re.IGNORECASE,
)

MIXED_CONTENT_HEADING = re.compile(
    r"\b(?:abstract|introduction|background|methods?|methodology|results?|"
    r"discussion|conclusions?|keywords?)\s*:",
    re.IGNORECASE,
)


class PDFProcessingError(ValueError):
    """Raised when an uploaded file cannot be processed as a PDF."""


def validate_pdf(pdf_bytes: bytes, filename: str) -> None:
    """Check the extension, signature, encryption, and basic PDF integrity."""
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Unsupported file type. Please upload a PDF.")
    if not pdf_bytes:
        raise PDFProcessingError("The uploaded PDF is empty.")
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise PDFProcessingError("The uploaded file does not have a valid PDF signature.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as error:
        logger.info("Rejected invalid PDF %r: %s", filename, error)
        raise PDFProcessingError("The PDF is invalid or corrupted.") from error

    try:
        if document.needs_pass:
            raise PDFProcessingError(
                "This PDF is encrypted. Please upload an unlocked PDF."
            )
        if document.page_count == 0:
            raise PDFProcessingError("The PDF contains no pages.")
    finally:
        document.close()


def _clean_block_text(text: str) -> str:
    """Normalize line wrapping without changing scientific values or symbols."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", text)
    text = re.sub(r"(?<![.!?:;])\n(?!\s*\n)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _block_record(
    block: tuple[Any, ...],
    page_number: int,
    typography: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert a PyMuPDF text block into a JSON-ready record."""
    if len(block) < 7 or block[6] != 0:
        return None
    original_text = str(block[4]).strip()
    cleaned_text = _clean_block_text(original_text)
    if not cleaned_text:
        return None
    record = {
        "block_id": f"P{page_number:04d}-B{int(block[5]):04d}",
        "original_text": original_text,
        "cleaned_text": cleaned_text,
        "bbox": [round(float(value), 2) for value in block[:4]],
        "page_number": page_number,
        "is_repeated_header_footer": False,
    }
    if typography:
        record.update(typography)
    return record


def _block_typography(page: Any) -> dict[tuple[float, ...], dict[str, Any]]:
    """Collect compact font cues for text blocks without changing their text."""
    styles: dict[tuple[float, ...], dict[str, Any]] = {}
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        spans = [
            span
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        ]
        if not spans:
            continue
        total_chars = sum(len(span["text"].strip()) for span in spans)
        bold_chars = sum(
            len(span["text"].strip())
            for span in spans
            if span.get("flags", 0) & 16 or "bold" in span.get("font", "").lower()
        )
        key = tuple(round(float(value), 2) for value in block["bbox"])
        styles[key] = {
            "font_size": round(max(float(span["size"]) for span in spans), 2),
            "is_bold": bold_chars > total_chars / 2,
        }
    return styles


def _metadata_match(text: str) -> tuple[str, str] | None:
    """Return a high-confidence metadata classification for a labeled block."""
    for category, pattern, reason in METADATA_LABELS:
        if pattern.search(text):
            return category, reason
    for category, pattern in DECLARATION_LABELS:
        if pattern.search(text):
            return category, f"Explicit {category.replace('_', ' ')} section label."
    if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.IGNORECASE):
        return "correspondence", "Email address is presented as contact information."
    if re.match(
        r"^\s*(?:the\s+)?authors?\s+(?:declare|report)\s+"
        r"(?:no\s+)?(?:competing|conflicts?\s+of)\s+interests?\b",
        text,
        re.IGNORECASE,
    ):
        return (
            "conflict_of_interest_declaration",
            "Explicit author conflict-of-interest declaration.",
        )
    return None


def _same_column(
    first: dict[str, Any], second: dict[str, Any], page_width: float
) -> bool:
    first_x0, _, first_x1, _ = first["bbox"]
    second_x0, _, second_x1, _ = second["bbox"]
    overlap = max(0.0, min(first_x1, second_x1) - max(first_x0, second_x0))
    narrower_width = max(1.0, min(first_x1 - first_x0, second_x1 - second_x0))
    return overlap / narrower_width >= 0.25 or abs(first_x0 - second_x0) <= page_width * 0.12


def _classify_page_blocks(page: dict[str, Any]) -> list[dict[str, Any]]:
    """Separate explicit publisher metadata while retaining all other blocks."""
    blocks = page["blocks"]
    page_width = page["width"]
    page_height = page["height"]
    for block in blocks:
        match = _metadata_match(block["cleaned_text"])
        if match:
            # A DOI line inside the bibliography (not page 1 publisher header)
            # must NOT be reclassified as journal publication metadata.
            if (
                match[0] == "journal_publication_details"
                and page["page_number"] > 1
                and re.match(r"^\s*doi\s*:\s*10\.", block["cleaned_text"], re.IGNORECASE)
            ):
                block["segment_category"] = "scientific_content"
                block["classification_reason"] = (
                    "DOI line on interior/bibliography page retained for reference parsing."
                )
            elif (
                block["bbox"][2] - block["bbox"][0] >= page_width * 0.62
                and MIXED_CONTENT_HEADING.search(block["cleaned_text"])
            ):
                block["segment_category"] = "uncertain"
                block["classification_reason"] = (
                    "A wide text block combines a publication-metadata label with "
                    "manuscript content; retained for review."
                )
            else:
                block["segment_category"], block["classification_reason"] = match
        elif (
            page["page_number"] == 1
            and METADATA_HINT.search(block["cleaned_text"])
            and block["bbox"][2] - block["bbox"][0] < page_width * 0.48
            and (
                block.get("is_bold", False)
                or block.get("font_size", 100.0) <= 8.5
            )
        ):
            block["segment_category"] = "uncertain"
            block["classification_reason"] = (
                "Front-page text contains a publication-metadata cue but no "
                "confident metadata label; retained for review."
            )
        else:
            block["segment_category"] = "scientific_content"
            block["classification_reason"] = (
                "No high-confidence publication-metadata label was found; retained."
            )

    spatial_blocks = sorted(blocks, key=lambda item: (item["bbox"][1], item["bbox"][0]))
    continuation_categories = {
        "recommended_citation",
        "copyright_and_licensing",
        "correspondence",
        "editor_and_reviewer_information",
        "journal_publication_details",
        "acknowledgements",
        "funding_declaration",
        "conflict_of_interest_declaration",
        "ethics_and_approval_declaration",
        "informed_consent_declaration",
        "data_availability_declaration",
    }
    anchors = [
        block
        for block in spatial_blocks
        if block["segment_category"] in continuation_categories
    ]
    for anchor in anchors:
        previous = anchor
        for candidate in spatial_blocks:
            if candidate["bbox"][1] < previous["bbox"][3] or candidate is anchor:
                continue
            if not _same_column(previous, candidate, page_width):
                continue
            vertical_gap = candidate["bbox"][1] - previous["bbox"][3]
            if vertical_gap > max(18.0, page_height * 0.025):
                break
            if re.match(r"^\s*\[\d+\]\s+", candidate["cleaned_text"]):
                break
            is_citation_details = (
                anchor["segment_category"] == "recommended_citation"
                and candidate["segment_category"] == "journal_publication_details"
            )
            is_license_continuation = (
                anchor["segment_category"] == "copyright_and_licensing"
                and candidate["segment_category"] == "uncertain"
                and LICENSE_CONTINUATION.search(candidate["cleaned_text"])
            )
            if (
                candidate["segment_category"]
                not in ("scientific_content", anchor["segment_category"])
                and not is_citation_details
                and not is_license_continuation
            ):
                break
            anchor_size = anchor.get("font_size")
            candidate_size = candidate.get("font_size")
            if (
                anchor_size is not None
                and candidate_size is not None
                and abs(anchor_size - candidate_size) > 2.5
            ):
                break
            if SECTION_BOUNDARY.fullmatch(candidate["cleaned_text"]):
                break
            candidate["segment_category"] = anchor["segment_category"]
            candidate["classification_reason"] = (
                "Adjacent same-column continuation of a labeled publication-metadata block."
            )
            previous = candidate

    return [
        {
            "segment_id": block["block_id"],
            "segment_category": block["segment_category"],
            "original_text": block["original_text"],
            "text": block["cleaned_text"],
            "page_number": block["page_number"],
            "bbox": block["bbox"],
            "block_id": block["block_id"],
            "classification_reason": block["classification_reason"],
        }
        for block in blocks
        if not block["is_repeated_header_footer"]
    ]


def _reading_order(
    blocks: list[dict[str, Any]], page_width: float
) -> list[dict[str, Any]]:
    """Order text blocks by columns when a page has a clear two-column layout."""
    if len(blocks) < 4:
        return sorted(blocks, key=lambda item: (item["bbox"][1], item["bbox"][0]))

    spans = [
        block
        for block in blocks
        if block["bbox"][2] - block["bbox"][0] >= page_width * 0.62
    ]
    columns = [block for block in blocks if block not in spans]
    left = [block for block in columns if (block["bbox"][0] + block["bbox"][2]) / 2 < page_width / 2]
    right = [block for block in columns if block not in left]
    if len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda item: (item["bbox"][1], item["bbox"][0]))

    ordered: list[dict[str, Any]] = []
    remaining = list(columns)
    for spanning_block in sorted(spans, key=lambda item: item["bbox"][1]):
        above = [
            block for block in remaining if block["bbox"][1] < spanning_block["bbox"][1]
        ]
        ordered.extend(
            sorted(above, key=lambda item: (item["bbox"][0] >= page_width / 2, item["bbox"][1]))
        )
        remaining = [block for block in remaining if block not in above]
        ordered.append(spanning_block)
    ordered.extend(
        sorted(
            remaining,
            key=lambda item: (item["bbox"][0] >= page_width / 2, item["bbox"][1]),
        )
    )
    return ordered


def _repeated_marginal_text(pages: list[dict[str, Any]]) -> set[str]:
    """Find normalized text repeated at page margins, such as running headers."""
    appearances: Counter[str] = Counter()
    for page in pages:
        height = page["height"]
        seen_on_page: set[str] = set()
        for block in page["blocks"]:
            y0, y1 = block["bbox"][1], block["bbox"][3]
            if y0 <= height * 0.12 or y1 >= height * 0.88:
                normalized = re.sub(r"\d+", "#", block["cleaned_text"].lower())
                normalized = re.sub(r"\s+", " ", normalized).strip()
                if len(normalized) >= 4:
                    seen_on_page.add(normalized)
        appearances.update(seen_on_page)

    threshold = max(2, math.ceil(len(pages) / 2))
    return {text for text, count in appearances.items() if count >= threshold}


def extract_pdf(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    """Extract page text and classify blocks into manuscript and metadata segments."""
    validate_pdf(pdf_bytes, filename)
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages: list[dict[str, Any]] = []
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            typography = _block_typography(page)
            blocks = [
                record
                for block in page.get_text("blocks", sort=False)
                if (
                    record := _block_record(
                        block,
                        page_number,
                        typography.get(
                            tuple(round(float(value), 2) for value in block[:4])
                        ),
                    )
                )
                is not None
            ]
            blocks = _reading_order(blocks, float(page.rect.width))
            pages.append(
                {
                    "page_number": page_number,
                    "original_text": page.get_text("text", sort=False),
                    "cleaned_text": "",
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                    "blocks": blocks,
                }
            )

        repeated_text = _repeated_marginal_text(pages)
        paragraphs: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        for page in pages:
            for block in page["blocks"]:
                normalized = re.sub(r"\d+", "#", block["cleaned_text"].lower())
                normalized = re.sub(r"\s+", " ", normalized).strip()
                if normalized in repeated_text:
                    block["is_repeated_header_footer"] = True
            segments.extend(_classify_page_blocks(page))
            page_text: list[str] = []
            for block in page["blocks"]:
                if block["is_repeated_header_footer"]:
                    continue
                page_text.append(block["cleaned_text"])
                if block["segment_category"] != "scientific_content" and (
                    block["segment_category"] != "uncertain"
                ):
                    continue
                paragraphs.append(
                    {
                        "paragraph_id": f"P{len(paragraphs) + 1:06d}",
                        "original_text": block["original_text"],
                        "text": block["cleaned_text"],
                        "page_number": page["page_number"],
                        "bbox": block["bbox"],
                        "block_id": block["block_id"],
                        "segment_category": block["segment_category"],
                        "classification_reason": block["classification_reason"],
                    }
                )
            page["cleaned_text"] = "\n\n".join(page_text)

        warnings: list[str] = []
        if not any(page["cleaned_text"] for page in pages):
            warnings.append(
                "No extractable text was found. This PDF may be scanned; OCR is not "
                "implemented in this stage."
            )
        else:
            empty_pages = [
                page["page_number"] for page in pages if not page["cleaned_text"]
            ]
            if empty_pages:
                warning_pages = ", ".join(str(number) for number in empty_pages)
                warnings.append(
                    f"No extractable text was found on page(s) {warning_pages}; "
                    "these pages may be scanned."
                )

        repeated_count = sum(
            block["is_repeated_header_footer"]
            for page in pages
            for block in page["blocks"]
        )
        if repeated_count:
            warnings.append(
                f"Removed {repeated_count} repeated header/footer text block(s) from "
                "the cleaned reading text; original page text remains available."
            )

        return {
            "document": {
                "original_filename": Path(filename).name,
                "file_size_bytes": len(pdf_bytes),
                "page_count": document.page_count,
                "metadata": document.metadata or {},
                "stored_filename": None,
            },
            "pages": pages,
            "paragraphs": paragraphs,
            "segments": segments,
            "publication_metadata": [
                segment
                for segment in segments
                if segment["segment_category"]
                not in ("scientific_content", "uncertain")
            ],
            "uncertain_segments": [
                segment
                for segment in segments
                if segment["segment_category"] == "uncertain"
            ],
            "warnings": warnings,
        }
    finally:
        document.close()
