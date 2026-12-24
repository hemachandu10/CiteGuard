"""Focused tests for Stage 2 PDF, bibliography, citation, and JSON processing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from modules.citation_extraction.extractor import (
    build_citation_data,
    extract_references,
)
from modules.pdf_processing.pipeline import process_manuscript
from modules.pdf_processing.processor import PDFProcessingError, extract_pdf
from modules.pdf_processing.storage import save_processed_json, save_uploaded_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDFS = [
    PROJECT_ROOT / "data" / "uploads" / "paper 1.pdf",
    PROJECT_ROOT / "data" / "uploads" / "paper 2.pdf",
    PROJECT_ROOT / "data" / "uploads" / "paper 3.pdf",
]


def _make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _make_layout_pdf(sidebar_lines: list[str], body_lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    for index, text in enumerate(sidebar_lines):
        page.insert_text((42, 60 + index * 14), text, fontsize=8)
    for index, text in enumerate(body_lines):
        page.insert_text((245, 250 + index * 22), text, fontsize=10)
    reference_page = document.new_page(width=612, height=792)
    reference_page.insert_text((72, 72), "References")
    reference_page.insert_text(
        (72, 94),
        "World Health Organization (2020). Guidance for public health practice.",
    )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _reference(reference_id: str, authors: str = "Smith, J.", year: str = "2022"):
    return {
        "reference_id": reference_id,
        "original_text": f"{authors} ({year}). A reliable example article title.",
        "authors": authors,
        "publication_year": year,
        "doi": None,
        "title": "A reliable example article title",
        "source_page_range": [2, 2],
        "source_pages": [2],
    }


def _paragraph(text: str, page_number: int = 1) -> dict[str, Any]:
    return {
        "paragraph_id": "P000001",
        "original_text": text,
        "text": text,
        "page_number": page_number,
        "bbox": [10.0, 10.0, 200.0, 40.0],
        "block_id": "P0001-B0000",
    }


def test_extract_pdf_preserves_original_and_cleaned_page_text() -> None:
    extracted = extract_pdf(
        _make_pdf("Scientific results include 37% improvement, 5 mg/mL, and café."),
        "sample.pdf",
    )

    assert extracted["document"]["page_count"] == 1
    assert extracted["pages"][0]["page_number"] == 1
    assert "37% improvement" in extracted["pages"][0]["original_text"]
    assert "5 mg/mL" in extracted["pages"][0]["cleaned_text"]
    assert "café" in extracted["pages"][0]["cleaned_text"]
    assert extracted["paragraphs"][0]["bbox"]


@pytest.mark.parametrize(
    ("pdf_bytes", "filename"),
    [(b"", "empty.pdf"), (b"not a pdf", "invalid.pdf"), (b"%PDF-1.4", "broken.pdf")],
)
def test_empty_invalid_and_corrupt_pdfs_are_rejected(
    pdf_bytes: bytes, filename: str
) -> None:
    with pytest.raises(PDFProcessingError):
        extract_pdf(pdf_bytes, filename)


def test_non_pdf_extension_is_rejected() -> None:
    with pytest.raises(PDFProcessingError, match="Unsupported file type"):
        extract_pdf(_make_pdf("text"), "manuscript.txt")


def test_encrypted_pdf_is_rejected() -> None:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "locked")
    encrypted_bytes = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    document.close()

    with pytest.raises(PDFProcessingError, match="encrypted"):
        extract_pdf(encrypted_bytes, "encrypted.pdf")


def test_scanned_pdf_without_text_returns_clear_warning() -> None:
    document = pymupdf.open()
    document.new_page()
    empty_page_pdf = document.tobytes()
    document.close()

    extracted = extract_pdf(empty_page_pdf, "scan.pdf")

    assert any("scanned" in warning.lower() for warning in extracted["warnings"])


def test_uploaded_pdfs_use_safe_unique_names(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf("local test")
    first = save_uploaded_pdf(pdf_bytes, "..\\unsafe manuscript.pdf", tmp_path)
    second = save_uploaded_pdf(pdf_bytes, "..\\unsafe manuscript.pdf", tmp_path)

    assert first != second
    assert first.parent == tmp_path
    assert "/" not in first.name and "\\" not in first.name
    assert first.read_bytes() == second.read_bytes() == pdf_bytes


def test_single_and_multiple_numbered_citations_are_extracted() -> None:
    result = build_citation_data(
        [_paragraph("Prior work supports this effect [1]. Related results agree [1, 2].")],
        [_reference("1"), _reference("2", "Jones, A.")],
    )

    assert [citation["citation_marker"] for citation in result["citations"]] == [
        "[1]",
        "[1, 2]",
    ]
    assert all(citation["mapping_status"] == "mapped" for citation in result["citations"])


def test_citation_range_expands_reference_ids_and_keeps_marker() -> None:
    result = build_citation_data(
        [_paragraph("Prior studies report this outcome [1–3].")],
        [_reference("1"), _reference("2"), _reference("3")],
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == "[1–3]"
    assert citation["reference_ids"] == ["1", "2", "3"]
    assert citation["mapping_status"] == "mapped"


@pytest.mark.parametrize(
    ("text", "expected_marker", "expected_ids", "expected_format"),
    [
        ("Results were reported (1).", "(1)", ["1"], "numeric_parenthetical"),
        ("Results were reported (1-3).", "(1-3)", ["1", "2", "3"], "numeric_parenthetical"),
        ("Results were reported [1-3].", "[1-3]", ["1", "2", "3"], "numeric_bracket"),
    ],
)
def test_common_single_and_ascii_hyphen_citation_forms(
    text: str, expected_marker: str, expected_ids: list[str], expected_format: str
) -> None:
    result = build_citation_data(
        [_paragraph(text)], [_reference("1"), _reference("2"), _reference("3")]
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == expected_marker
    assert citation["reference_ids"] == expected_ids
    assert citation["citation_format"] == expected_format


def test_multiple_citation_occurrences_in_one_sentence_are_kept() -> None:
    result = build_citation_data(
        [_paragraph("Earlier findings [1] and later work [2] agree.")],
        [_reference("1"), _reference("2")],
    )

    assert [citation["citation_marker"] for citation in result["citations"]] == [
        "[1]",
        "[2]",
    ]
    assert len(result["citation_bearing_sentences"]) == 1
    assert len(result["citation_bearing_sentences"][0]["citation_ids"]) == 2


def test_parenthetical_numeric_citations_map_and_false_positives_are_ignored() -> None:
    result = build_citation_data(
        [
            _paragraph(
                "The finding was replicated (1, 2). Figure [1] and Section (2) "
                "are labels; Eq. (1) shows x = 1."
            )
        ],
        [_reference("1"), _reference("2")],
    )

    assert [citation["citation_marker"] for citation in result["citations"]] == [
        "(1, 2)"
    ]
    assert result["citations"][0]["citation_format"] == "numeric_parenthetical"


def test_author_year_citation_maps_reliably() -> None:
    result = build_citation_data(
        [_paragraph("This result is consistent with earlier work (Smith et al., 2022).")],
        [_reference("R0001", "Smith, J. et al.", "2022")],
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == "(Smith et al., 2022)"
    assert citation["reference_ids"] == ["R0001"]
    assert citation["mapping_status"] == "mapped"


def test_dataset_and_benchmark_year_labels_are_separate_from_citations() -> None:
    result = build_citation_data(
        [
            _paragraph(
                "The dataset benchmark reports accuracy = 96.2% (SKINSET 2021)."
            )
        ],
        [_reference("1")],
    )

    assert result["citations"] == []
    assert result["false_positive_citations"][0]["citation_marker"] == (
        "(SKINSET 2021)"
    )
    assert result["false_positive_citations"][0]["classification"] == (
        "confirmed_false_positive"
    )


def test_challenge_name_with_year_is_not_removed_as_an_acronym_only_rule() -> None:
    result = build_citation_data(
        [
            _paragraph(
                "The MICCAI Challenge 2020 benchmark reached 91% accuracy "
                "in evaluation (MICCAI Challenge 2020)."
            )
        ],
        [_reference("1")],
    )

    assert result["citations"] == []
    assert result["false_positive_citations"][0]["citation_marker"] == (
        "(MICCAI Challenge 2020)"
    )


def test_conference_year_label_is_separated_from_citations() -> None:
    result = build_citation_data(
        [_paragraph("The conference proceedings mention (ICML 2020).")],
        [_reference("1")],
    )

    assert result["citations"] == []
    assert result["false_positive_citations"][0]["citation_marker"] == (
        "(ICML 2020)"
    )


def test_unmatched_model_year_expression_remains_ambiguous() -> None:
    result = build_citation_data(
        [_paragraph("The model architecture (BERT 2018) was used.")],
        [_reference("1")],
    )

    assert result["citations"][0]["citation_marker"] == "(BERT 2018)"
    assert result["citations"][0]["mapping_status"] == "ambiguous"


def test_organizational_author_year_citation_maps() -> None:
    result = build_citation_data(
        [_paragraph("The guideline is consistent with (World Health Organization, 2020).")],
        [_reference("R0001", "World Health Organization", "2020")],
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == "(World Health Organization, 2020)"
    assert citation["reference_ids"] == ["R0001"]
    assert citation["mapping_status"] == "mapped"


def test_acronym_organization_year_is_kept_when_bibliography_matches() -> None:
    result = build_citation_data(
        [_paragraph("WHO (2020) issued the relevant guidance.")],
        [_reference("R0001", "WHO", "2020")],
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == "WHO (2020)"
    assert citation["mapping_status"] == "mapped"


def test_corporate_author_is_extracted_from_unumbered_reference() -> None:
    references, _, warnings = extract_references(
        [
            _paragraph("References", 2),
            _paragraph(
                "World Health Organization (2020). Guidance for public health practice.",
                2,
            ),
        ]
    )

    assert warnings == []
    assert references[0]["authors"] == "World Health Organization"
    assert references[0]["publication_year"] == "2020"


def test_unmatched_author_year_is_retained_as_ambiguous_or_unresolved() -> None:
    ambiguous = build_citation_data(
        [_paragraph("The observed value was 42 (Taylor 2020).")],
        [_reference("1")],
    )["citations"][0]
    unresolved = build_citation_data(
        [_paragraph("The observed change occurred (Taylor, 2020).")],
        [_reference("1")],
    )["citations"][0]

    assert ambiguous["mapping_status"] == "ambiguous"
    assert ambiguous["mapping_reason"]
    assert unresolved["mapping_status"] == "unresolved"
    assert "Taylor" in unresolved["mapping_reason"]


def test_narrative_author_year_citation_maps_reliably() -> None:
    result = build_citation_data(
        [_paragraph("Smith et al. (2022) reported a similar result.")],
        [_reference("R0001", "Smith, J. et al.", "2022")],
    )

    citation = result["citations"][0]
    assert citation["citation_marker"] == "Smith et al. (2022)"
    assert citation["reference_ids"] == ["R0001"]
    assert citation["mapping_status"] == "mapped"


def test_ambiguous_and_unsupported_citation_markers_are_flagged() -> None:
    result = build_citation_data(
        [
            _paragraph(
                "Prior studies reported an effect (9). Other results use [1, 2a]."
            )
        ],
        [_reference("1")],
    )

    assert [citation["mapping_status"] for citation in result["citations"]] == [
        "ambiguous",
        "ambiguous",
    ]
    assert result["citations"][1]["citation_format"] == "unsupported"
    assert result["warnings"]


def test_multiline_references_keep_original_text_and_page_range() -> None:
    paragraphs = [
        _paragraph("References", 2),
        _paragraph(
            "[1] Smith, J. (2022). A reliable example article title. Journal of Tests.",
            2,
        ),
        _paragraph("Additional page-spanning details. doi:10.1234/example", 3),
        _paragraph("[2] Jones, A. (2021). Another article title. Journal of Tests.", 3),
    ]

    references, body, warnings = extract_references(paragraphs)

    assert [reference["reference_id"] for reference in references] == ["1", "2"]
    assert "Additional page-spanning details" in references[0]["original_text"]
    assert references[0]["source_page_range"] == [2, 3]
    assert references[0]["authors"] == "Smith, J"
    assert references[0]["publication_year"] == "2022"
    assert references[0]["title"] == "A reliable example article title"
    assert references[0]["doi"] == "10.1234/example"
    assert body == []
    assert warnings == []


def test_unresolved_citation_is_reported_without_false_mapping() -> None:
    result = build_citation_data(
        [_paragraph("A relevant result is cited here [9].")], [_reference("1")]
    )

    assert result["citations"][0]["mapping_status"] == "unresolved"
    assert result["citations"][0]["unresolved_reference_ids"] == ["9"]
    assert result["unresolved_citations"] == result["citations"]


def test_json_output_is_saved_as_structured_utf8_json(tmp_path: Path) -> None:
    result = process_manuscript(
        _make_pdf("A scientific statement [1].\n\nReferences\n[1] Smith, J. (2022). "
                  "A reliable example article title."),
        "sample.pdf",
    )
    output_path = save_processed_json(result, "sample.pdf", tmp_path)
    loaded = json.loads(output_path.read_text(encoding="utf-8"))

    assert output_path.suffix == ".json"
    assert loaded["schema_version"] == "1.2"
    assert loaded["pages"][0]["page_number"] == 1
    assert loaded["sentences"][0]["sentence_id"] == "S000001"


@pytest.mark.parametrize(
    "heading",
    [
        "CITATION:",
        "CITATION",
        "Citation:",
        "How to cite",
        "Suggested citation",
        "Recommended citation",
    ],
)
def test_recommended_citation_blocks_do_not_enter_scientific_content(
    heading: str,
) -> None:
    result = process_manuscript(
        _make_layout_pdf(
            [
                heading,
                "Furriel BCRS and Reis MRC (2024). Recommended paper title.",
                "Journal of Tests, 12, 1-8. doi: 10.1234/example",
            ],
            [
                "Abstract: This scientific abstract is preserved.",
                "World Health Organization (2020) issued guidance.",
            ],
        ),
        "layout.pdf",
    )

    citations = result["citations"]
    assert len(citations) == 1
    assert citations[0]["citation_marker"] == "World Health Organization (2020)"
    assert citations[0]["mapping_status"] == "mapped"
    assert citations[0]["pdf_page_number"] == 1
    assert any("scientific abstract is preserved" in sentence["text"]
               for sentence in result["sentences"])
    recommended = [
        segment
        for segment in result["publication_metadata"]
        if segment["segment_category"] == "recommended_citation"
    ]
    assert len(recommended) == 3
    assert all(segment["page_number"] == 1 for segment in recommended)
    assert "Furriel" in " ".join(segment["original_text"] for segment in recommended)
    assert "Furriel" in result["pages"][0]["cleaned_text"]


def test_publication_notices_dates_and_affiliations_are_separated() -> None:
    result = process_manuscript(
        _make_layout_pdf(
            [
                "1 Department of Dermatology, Example University",
                "* Correspondence: author@example.org",
                "Received: 1 January 2024",
                "Accepted: 4 January 2024",
                "Published: 5 January 2024",
                "Edited by: Editorial Reviewer",
                "Copyright: © 2024 by the authors.",
                "Creative Commons Attribution License.",
                "Acknowledgements: We thank the study participants.",
                "Funding: No funding was received.",
                "Conflict of interest: The authors report no competing interests.",
            ],
            ["Abstract: This manuscript content remains available."],
        ),
        "metadata.pdf",
    )

    categories = {
        segment["segment_category"] for segment in result["publication_metadata"]
    }
    assert {
        "author_affiliations",
        "correspondence",
        "publication_dates",
        "editor_and_reviewer_information",
        "copyright_and_licensing",
        "acknowledgements",
        "funding_declaration",
        "conflict_of_interest_declaration",
    }.issubset(categories)
    assert all(segment["page_number"] == 1 for segment in result["publication_metadata"])
    assert any("author@example.org" in segment["original_text"]
               for segment in result["publication_metadata"])
    assert "author@example.org" in result["pages"][0]["original_text"]
    assert any("manuscript content remains" in paragraph["text"]
               for paragraph in result["paragraphs"])


def test_two_column_metadata_exclusion_keeps_first_page_organizational_citation() -> None:
    result = process_manuscript(
        _make_layout_pdf(
            ["Suggested citation", "Suggested Author (2024). Example title."],
            [
                "Abstract: Skin cancer detection is a scientific topic.",
                "World Health Organization (2020) issued guidance.",
            ],
        ),
        "two-column.pdf",
    )

    assert len(result["citations"]) == 1
    assert result["citations"][0]["mapping_status"] == "mapped"
    assert result["citations"][0]["pdf_page_number"] == 1
    assert result["citations"][0]["segment_category"] == "scientific_content"
    assert result["publication_metadata"][0]["segment_category"] == (
        "recommended_citation"
    )
    assert all(
        sentence["segment_category"] in ("scientific_content", "uncertain")
        for sentence in result["sentences"]
    )
    assert all(
        reference["segment_category"] == "bibliography"
        for reference in result["references"]
    )


def test_uncertain_metadata_like_content_is_retained_and_flagged() -> None:
    result = process_manuscript(
        _make_layout_pdf(
            ["Published by World Health Organization (2020)."],
            ["Abstract: This separate scientific abstract is preserved."],
        ),
        "uncertain-layout.pdf",
    )

    assert len(result["uncertain_segments"]) == 1
    assert result["uncertain_segments"][0]["page_number"] == 1
    assert result["uncertain_segments"][0]["block_id"] in {
        paragraph["block_id"] for paragraph in result["paragraphs"]
    }
    assert any("World Health Organization (2020)" in citation["citation_marker"]
               for citation in result["citations"])


def test_wide_mixed_metadata_and_abstract_block_is_retained_for_review() -> None:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((42, 72), "Citation: Doe J (2024). Recommended citation.")
    page.insert_text(
        (245, 72), "Abstract: World Health Organization (2020) issued guidance."
    )
    reference_page = document.new_page()
    reference_page.insert_text((72, 72), "References")
    reference_page.insert_text(
        (72, 94),
        "World Health Organization (2020). Guidance for public health practice.",
    )
    pdf_bytes = document.tobytes()
    document.close()
    result = process_manuscript(pdf_bytes, "mixed-block.pdf")

    mixed = [
        segment
        for segment in result["uncertain_segments"]
        if "Citation:" in segment["original_text"]
    ]
    assert mixed
    assert "Abstract:" in mixed[0]["original_text"]
    assert mixed[0]["page_number"] == 1
    assert any(
        citation["citation_marker"] == "World Health Organization (2020)"
        and citation["mapping_status"] == "mapped"
        for citation in result["citations"]
    )


@pytest.mark.parametrize("sample_pdf", SAMPLE_PDFS, ids=lambda path: path.name)
def test_real_sample_pdfs_process_without_modifying_sources(sample_pdf: Path) -> None:
    if not sample_pdf.is_file():
        pytest.skip(f"Optional gitignored sample PDF not present locally: {sample_pdf.name}")
    original_bytes = sample_pdf.read_bytes()
    result = process_manuscript(original_bytes, sample_pdf.name)

    assert result["document"]["page_count"] > 0
    assert len(result["pages"]) == result["document"]["page_count"]
    assert result["sentences"]
    assert result["citations"]
    assert result["references"]
    assert result["document"]["file_size_bytes"] == len(original_bytes)
    assert sample_pdf.read_bytes() == original_bytes


@pytest.mark.parametrize(
    ("sample_pdf", "expected_citations", "expected_mapped"),
    [
        (SAMPLE_PDFS[0], 246, 246),
        (SAMPLE_PDFS[1], 130, 130),
        (SAMPLE_PDFS[2], 196, 196),
    ],
    ids=["paper-1", "paper-2", "paper-3"],
)
def test_sample_pdf_citation_metrics_after_metadata_exclusion(
    sample_pdf: Path, expected_citations: int, expected_mapped: int
) -> None:
    if not sample_pdf.is_file():
        pytest.skip(f"Optional gitignored sample PDF not present locally: {sample_pdf.name}")
    result = process_manuscript(sample_pdf.read_bytes(), sample_pdf.name)

    assert len(result["citations"]) == expected_citations
    assert sum(citation["mapping_status"] == "mapped" for citation in result["citations"]) == (
        expected_mapped
    )
    assert not result["unresolved_citations"]
    if sample_pdf.name == "paper 1.pdf":
        assert any(
            segment["segment_category"] == "copyright_and_licensing"
            and "creativecommons.org" in segment["original_text"]
            for segment in result["publication_metadata"]
        )
    if sample_pdf.name == "paper 3.pdf":
        assert any(
            paragraph["page_number"] == 6 and paragraph["text"].strip() == "types"
            for paragraph in result["paragraphs"]
        )
