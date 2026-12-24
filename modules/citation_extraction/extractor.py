"""Extract bibliography entries and traceable citation-bearing sentences."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)

REFERENCE_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?(?:references|bibliography|literature cited)\s*:?\s*$",
    re.IGNORECASE,
)
END_SECTION_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?"
    r"(?:acknowledg(?:e)?ments?|appendix|appendices|supplementary material)\b",
    re.IGNORECASE,
)
NUMBERED_REFERENCE = re.compile(r"^\s*(?:\[(\d+)\]|\((\d+)\)|(\d+)[.)])\s*(.*)$")
NUMBER_PREFIX = re.compile(r"^\s*(?:\[\d+\]|\(\d+\)|\d+[.)])\s*")
AUTHOR_REFERENCE = re.compile(
    r"^\s*[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’-]+"
    r"(?:\s+et\s+al\.|,\s*(?:[A-Z]\.?\s*){1,5})"
    r".{0,180}\b(?:18|19|20)\d{2}[a-z]?\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b((?:18|19|20)\d{2}[a-z]?)\b")
AUTHOR_NAME = r"[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’-]+,\s*(?:[A-Z]\.\s*){1,5}"
AUTHOR_LIST = re.compile(
    rf"^\s*({AUTHOR_NAME}(?:\s*(?:;|&|,\s*&?)\s*{AUTHOR_NAME})*)"
)
AUTHOR_ET_AL = re.compile(
    r"^\s*([A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’-]+\s+et\s+al\.?)",
    re.IGNORECASE,
)
CORPORATE_AUTHOR = re.compile(
    r"^\s*(?P<authors>[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9&.'’\-]*"
    r"(?:\s+(?:[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9&.'’\-]*|of|for|and|the|at|in|on)){0,7})"
    r"\s*(?:\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)|,\s*(?:18|19|20)\d{2}[a-z]?\b)",
    re.IGNORECASE,
)
DOI_PATTERN = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)"
    r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+)",
    re.IGNORECASE,
)
NUMERIC_LIST = r"\d+(?:\s*[,;，]\s*\d+|\s*[-–—]\s*\d+)*"
BRACKET_CITATION = re.compile(rf"(?<!\w)\[(?P<body>{NUMERIC_LIST})\]")
PARENTHETICAL_CITATION = re.compile(rf"(?<!\w)\((?P<body>{NUMERIC_LIST})\)")
AUTHOR_TOKEN = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9'’.-]*"
AUTHOR_GROUP = (
    rf"{AUTHOR_TOKEN}(?:\s+(?:et\s+al\.?|&\s+{AUTHOR_TOKEN}|"
    rf"and\s+{AUTHOR_TOKEN}|{AUTHOR_TOKEN})){{0,4}}"
)
AUTHOR_YEAR_CITATION = re.compile(
    rf"(?<!\w)\((?P<authors>{AUTHOR_GROUP})(?P<comma>,)?\s*"
    r"(?P<year>(?:18|19|20)\d{2}[a-z]?)\)"
)
NARRATIVE_AUTHOR_YEAR_CITATION = re.compile(
    rf"(?<!\w)(?P<authors>{AUTHOR_GROUP})\s+"
    r"\((?P<year>(?:18|19|20)\d{2}[a-z]?)\)"
)
UNSUPPORTED_BRACKET_CITATION = re.compile(
    r"(?<!\w)\[(?P<body>\d+(?:\s*[,;]\s*\d+[A-Za-z]+)+)\]"
)
LIKELY_CITATION_CONTEXT = re.compile(
    r"\b(?:stud(?:y|ies)|research|results?|findings?|evidence|work|literature|"
    r"previous|prior|reported|demonstrated|shown|suggested|according|cited|"
    r"references?)\b",
    re.IGNORECASE,
)
AUTHOR_YEAR_CONTEXT = re.compile(
    r"\b(?:according\s+to|cited|reported|demonstrated|showed|suggested|"
    r"proposed|described|presented|introduced|developed|"
    r"argued|study|studies|research|prior|previous|work|evidence|"
    r"guideline|guidelines|recommendation|recommendations)\b",
    re.IGNORECASE,
)
DATASET_CONTEXT = re.compile(
    r"\b(?:dataset|data\s*set|benchmark|challenge|competition|contest|"
    r"leaderboard|corpus|training\s+set|test\s+set|validation\s+set|"
    r"evaluated\s+on|tested\s+on|trained\s+on|conference|symposium|"
    r"workshop|colloquium|congress|meeting|event|proceedings)\b",
    re.IGNORECASE,
)
METRIC_RESULT_CONTEXT = re.compile(
    r"\b(?:accuracy|precision|recall|specificity|auc|f1(?:[- ]score)?|"
    r"dice(?:[- ]score)?|performance|score)\b.{0,35}"
    r"(?:=|:)\s*\d+(?:\.\d+)?(?:\s*%|\b)",
    re.IGNORECASE,
)
DATASET_IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9-]{3,}\d{2,}\b")
AUTHOR_YEAR_MARKER = re.compile(
    r"\b(?P<author>[A-Z][A-Z0-9-]{1,})\s+"
    r"(?P<year>(?:18|19|20)\d{2}[a-z]?)\b"
)
IGNORED_NUMERIC_CONTEXT = re.compile(
    r"(?:\b(?:fig(?:ure)?|table|eq(?:uation)?|section|sec\.|appendix)\s*)$",
    re.IGNORECASE,
)
ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "et al.",
    "vs.",
    "etc.",
    "Fig.",
    "Eq.",
    "Dr.",
    "Prof.",
    "No.",
)


def _clean_reference_line(text: str) -> str:
    """Normalize extracted reference lines while retaining original text separately."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[^\W\d_])-\s*$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_reference_start(text: str) -> bool:
    return bool(NUMBERED_REFERENCE.match(text) or AUTHOR_REFERENCE.match(text))


def _reference_metadata(
    reference_text: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Extract conservative author, year, title, and DOI fields from a reference."""
    text = NUMBER_PREFIX.sub("", reference_text, count=1).strip()
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", text)
    text = re.sub(r"\s+", " ", text)
    year_match = YEAR_PATTERN.search(text)
    authors: str | None = None
    year: str | None = year_match.group(1) if year_match else None
    title: str | None = None

    author_match = (
        AUTHOR_LIST.match(text)
        or AUTHOR_ET_AL.match(text)
        or CORPORATE_AUTHOR.match(text)
    )
    if author_match:
        authors = author_match.group(1).strip(" .;,")
        remainder = text[author_match.end() :].strip(" .;,")
        remainder = re.sub(
            r"^\(?\b(?:18|19|20)\d{2}[a-z]?\)?[.,)]*\s*",
            "",
            remainder,
        )
        if remainder:
            first_segment = re.split(r"(?<=[.!?])\s+", remainder, maxsplit=1)[0]
            candidate = first_segment.strip(" .")
            if len(candidate.split()) >= 3 and not candidate.lower().startswith(
                ("vol.", "volume ", "pp.", "pages ")
            ):
                title = candidate

    doi_match = DOI_PATTERN.search(text)
    doi = doi_match.group(1).rstrip(".,;") if doi_match else None
    return authors, year, title, doi


def extract_references(
    paragraphs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Separate the bibliography from body paragraphs and parse its entries."""
    heading_index: int | None = None
    end_index = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        text = paragraph["text"].strip()
        if heading_index is None and REFERENCE_HEADING.fullmatch(text):
            heading_index = index
        elif heading_index is not None and END_SECTION_HEADING.match(text):
            end_index = index
            break
        elif (
            heading_index is not None
            and index > heading_index + 1
            and re.fullmatch(r"[A-Z]\s+[A-Z][A-Za-z0-9\-']+(?:\s+[A-Za-z0-9\-']+){1,8}", text)
            and not re.search(r"\b(?:18|19|20)\d{2}\b", text)
            and not text.endswith(".")
        ):
            # Stop bibliography before lettered Appendix headings like "A Retrieval Depth Ablation"
            end_index = index
            break

    if heading_index is None:
        return [], paragraphs, [
            "No References, Bibliography, or Literature Cited heading was found."
        ]

    body_paragraphs = paragraphs[:heading_index] + paragraphs[end_index:]
    reference_paragraphs = paragraphs[heading_index + 1 : end_index]
    warnings: list[str] = []
    if not reference_paragraphs:
        return [], body_paragraphs, [
            "A bibliography heading was found, but it contains no entries."
        ]

    groups: list[dict[str, Any]] = []
    pending_number: tuple[str, str, int] | None = None
    for paragraph in reference_paragraphs:
        raw_lines: list[str] = []
        for source_line in (paragraph["original_text"].splitlines() or [paragraph["original_text"]]):
            # Split inline bracketed reference entries merged onto a single line (e.g. "...2023. [19] Author...").
            raw_lines.extend(
                part
                for part in re.split(r"(?<=[.!?])\s+(?=\[\d+\]\s+[A-Z])", source_line)
                if part.strip()
            )
        for raw_line in raw_lines:
            cleaned_line = _clean_reference_line(raw_line)
            if not cleaned_line:
                continue
            numbered_match = NUMBERED_REFERENCE.match(cleaned_line)
            if numbered_match and not numbered_match.group(4).strip():
                pending_number = (
                    next(value for value in numbered_match.groups()[:3] if value),
                    raw_line.strip(),
                    paragraph["page_number"],
                )
                continue
            if pending_number:
                number, number_line, number_page = pending_number
                groups.append(
                    {
                        "lines": [number_line, raw_line.strip()],
                        "pages": list(dict.fromkeys([number_page, paragraph["page_number"]])),
                        "first_line": f"{number}. {cleaned_line}",
                    }
                )
                pending_number = None
                continue
            if _is_reference_start(cleaned_line) or not groups:
                groups.append(
                    {
                        "lines": [raw_line.strip()],
                        "pages": [paragraph["page_number"]],
                        "first_line": cleaned_line,
                    }
                )
            else:
                groups[-1]["lines"].append(raw_line.strip())
                if paragraph["page_number"] not in groups[-1]["pages"]:
                    groups[-1]["pages"].append(paragraph["page_number"])
    if pending_number:
        number, number_line, number_page = pending_number
        groups.append(
            {
                "lines": [number_line],
                "pages": [number_page],
                "first_line": f"{number}.",
            }
        )

    references: list[dict[str, Any]] = []
    for index, group in enumerate(groups, start=1):
        original_text = "\n".join(line for line in group["lines"] if line).strip()
        numbered_match = NUMBERED_REFERENCE.match(group["first_line"])
        reference_id = (
            next(value for value in numbered_match.groups()[:3] if value)
            if numbered_match
            else f"R{index:04d}"
        )
        authors, year, title, doi = _reference_metadata(original_text)
        source_pages = sorted(set(group["pages"]))
        references.append(
            {
                "reference_id": reference_id,
                "original_text": original_text,
                "authors": authors,
                "publication_year": year,
                "doi": doi,
                "title": title,
                "source_page_range": [source_pages[0], source_pages[-1]],
                "source_pages": source_pages,
            }
        )

    if not references:
        warnings.append("No individual bibliography entries could be extracted.")
    return references, body_paragraphs, warnings


def split_sentences(paragraph_text: str) -> list[str]:
    """Split a paragraph into sentences without breaking common abbreviations."""
    protected = paragraph_text
    for index, abbreviation in enumerate(ABBREVIATIONS):
        protected = protected.replace(abbreviation, abbreviation.replace(".", f"<P{index}>"))
    pieces = re.split(r'(?<=[.!?])["\')\]]*\s+(?=[A-Z0-9“"])', protected)
    return [
        re.sub(r"<P\d+>", ".", piece).strip()
        for piece in pieces
        if piece.strip()
    ]


def _numeric_reference_ids(body: str) -> tuple[list[str], bool]:
    """Expand a numeric citation list or range; flag malformed ranges."""
    values: list[str] = []
    for part in re.split(r"[,;，]", body):
        part = part.strip()
        range_match = re.fullmatch(r"(\d+)\s*[-–—]\s*(\d+)", part)
        if range_match:
            start, end = (int(value) for value in range_match.groups())
            if end < start or end - start > 100:
                return [], True
            values.extend(str(number) for number in range(start, end + 1))
        elif part.isdigit():
            values.append(part)
        else:
            return [], True
    return list(dict.fromkeys(values)), False


def _looks_like_numeric_citation(
    sentence: str,
    context_start: int,
    context_end: int,
    marker_body: str,
    is_parenthetical: bool,
    reference_ids: list[str],
) -> bool:
    """Reject likely figure, equation, section, year, and math-number references."""
    prefix = sentence[max(0, context_start - 32) : context_start]
    if IGNORED_NUMERIC_CONTEXT.search(prefix):
        return False
    if marker_body.isdigit() and 1800 <= int(marker_body) <= 2100:
        return False
    if is_parenthetical:
        vicinity = sentence[max(0, context_start - 24) : min(len(sentence), context_end + 24)]
        if re.search(r"[=<>≤≥±×*/^]", vicinity):
            return False
        if not reference_ids and not LIKELY_CITATION_CONTEXT.search(vicinity):
            return False
    return True


def _reference_index(references: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {reference["reference_id"]: reference for reference in references}


def _map_author_year(
    author: str, year: str, references: list[dict[str, Any]]
) -> list[str]:
    matches: list[str] = []
    author = re.sub(r"\s+et\s+al\.?$", "", author.strip(), flags=re.IGNORECASE)
    author_tokens = re.findall(AUTHOR_TOKEN, author)
    if not author_tokens:
        return matches
    normalized_author = re.sub(r"[^\w]+", " ", author.casefold()).strip()
    first_surname = author_tokens[0].casefold()
    is_author_group = bool(
        re.search(r"\s+(?:&|and)\s+", author, re.IGNORECASE)
        or re.search(r"\bet\s+al\.?", author, re.IGNORECASE)
    )
    for reference in references:
        author_text = (reference["authors"] or "").casefold()
        if reference["publication_year"] != year:
            continue
        normalized_reference = re.sub(r"[^\w]+", " ", author_text).strip()
        full_match = (
            len(normalized_author.split()) > 1
            and normalized_author in normalized_reference
        )
        surname_match = bool(
            re.search(rf"\b{re.escape(first_surname)}\b", author_text)
        )
        if full_match or (len(author_tokens) == 1 and surname_match) or (
            is_author_group and surname_match
        ):
            matches.append(reference["reference_id"])
    return matches


def _has_author_year_style(
    paragraphs: list[dict[str, Any]], references: list[dict[str, Any]]
) -> bool:
    """Use matched author-year forms or unnumbered references as style evidence."""
    has_numbered_references = any(
        reference["reference_id"].isdigit() for reference in references
    )
    if not has_numbered_references and any(
        not reference["reference_id"].isdigit() for reference in references
    ):
        return True
    for paragraph in paragraphs:
        for pattern in (AUTHOR_YEAR_CITATION, NARRATIVE_AUTHOR_YEAR_CITATION):
            for match in pattern.finditer(paragraph["text"]):
                if _map_author_year(
                    match.group("authors"), match.group("year"), references
                ):
                    return True
    return False


def _is_confirmed_non_citation_year(
    author: str,
    sentence: str,
    marker_start: int,
    marker_end: int,
    references: list[dict[str, Any]],
    has_author_year_style: bool,
    has_numbered_style: bool,
    has_comma: bool,
    is_narrative: bool,
) -> bool:
    """Identify acronym-year labels only when context also rules against citation use."""
    author = author.strip()
    explicit_label = bool(DATASET_CONTEXT.search(author))
    acronym_label = bool(re.fullmatch(r"[A-Z][A-Z0-9-]{1,}", author))
    if (
        not (acronym_label or explicit_label)
        or has_author_year_style
        or not has_numbered_style
        or has_comma
        or is_narrative
    ):
        return False
    marker_year = re.search(
        r"(?:18|19|20)\d{2}[a-z]?", sentence[marker_start:marker_end]
    )
    if not marker_year or _map_author_year(author, marker_year.group(0), references):
        return False

    vicinity = sentence[max(0, marker_start - 110) : min(len(sentence), marker_end + 80)]
    if AUTHOR_YEAR_CONTEXT.search(vicinity):
        return False
    if DATASET_CONTEXT.search(vicinity) or METRIC_RESULT_CONTEXT.search(vicinity):
        return True
    year_labels = {
        (match.group("author"), match.group("year"))
        for match in AUTHOR_YEAR_MARKER.finditer(sentence)
    }
    if len(year_labels) >= 2:
        return True
    return bool(
        DATASET_IDENTIFIER.search(vicinity)
        and BRACKET_CITATION.search(vicinity)
    )


def _author_year_mapping_reason(author: str, year: str, ambiguous: bool) -> str:
    if ambiguous:
        return (
            "The name-year expression has no bibliography match and lacks "
            "strong author-year citation evidence."
        )
    return f"No extracted reference matches author '{author}' and year '{year}'."


def _sentence_citations(
    sentence: str,
    references: list[dict[str, Any]],
    has_author_year_style: bool,
    has_numbered_style: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return citation candidates and confirmed non-citation year labels."""
    candidates: list[tuple[int, int, str, list[str], bool, str | None]] = []
    false_positives: list[dict[str, Any]] = []
    by_id = _reference_index(references)

    for match in BRACKET_CITATION.finditer(sentence):
        ids, ambiguous = _numeric_reference_ids(match.group("body"))
        if not _looks_like_numeric_citation(
            sentence,
            match.start(0),
            match.end(0),
            match.group("body"),
            False,
            ids,
        ):
            continue
        candidates.append(
            (match.start(), match.end(), "numeric_bracket", ids, ambiguous, None)
        )

    for match in UNSUPPORTED_BRACKET_CITATION.finditer(sentence):
        if any(start <= match.start() and match.end() <= end for start, end, *_ in candidates):
            continue
        candidates.append(
            (match.start(), match.end(), "unsupported", [], True, None)
        )

    for match in PARENTHETICAL_CITATION.finditer(sentence):
        if any(start <= match.start() and match.end() <= end for start, end, *_ in candidates):
            continue
        ids, ambiguous = _numeric_reference_ids(match.group("body"))
        if not _looks_like_numeric_citation(
            sentence,
            match.start(0),
            match.end(0),
            match.group("body"),
            True,
            ids,
        ):
            continue
        is_unmatched = not any(reference_id in by_id for reference_id in ids)
        candidates.append(
            (
                match.start(),
                match.end(),
                "numeric_parenthetical",
                ids,
                ambiguous or is_unmatched,
                None,
            )
        )

    for match in AUTHOR_YEAR_CITATION.finditer(sentence):
        author = match.group("authors")
        year = match.group("year")
        ids = _map_author_year(author, year, references)
        if not ids and _is_confirmed_non_citation_year(
            author,
            sentence,
            match.start(),
            match.end(),
            references,
            has_author_year_style,
            has_numbered_style,
            match.group("comma") is not None,
            False,
        ):
            false_positives.append(
                {
                    "citation_marker": match.group(0),
                    "associated_sentence": sentence,
                    "reason": (
                        "This uppercase name-year label occurs in a dataset, "
                        "benchmark, or performance-results context and does not "
                        "match an author-year reference."
                    ),
                }
            )
            continue
        ambiguous = not ids and not (
            has_author_year_style
            or match.group("comma") is not None
            or AUTHOR_YEAR_CONTEXT.search(sentence)
        )
        candidates.append(
            (
                match.start(),
                match.end(),
                "author_year",
                ids,
                ambiguous,
                _author_year_mapping_reason(author, year, ambiguous) if not ids else None,
            )
        )

    for match in NARRATIVE_AUTHOR_YEAR_CITATION.finditer(sentence):
        author = match.group("authors")
        year = match.group("year")
        ids = _map_author_year(author, year, references)
        ambiguous = not ids and not (
            has_author_year_style or AUTHOR_YEAR_CONTEXT.search(sentence)
        )
        candidates.append(
            (
                match.start(),
                match.end(),
                "author_year",
                ids,
                ambiguous,
                _author_year_mapping_reason(author, year, ambiguous)
                if not ids
                else None,
            )
        )

    candidates.sort(key=lambda item: item[0])
    extracted: list[dict[str, Any]] = []
    for start, end, citation_format, reference_ids, ambiguous, reason in candidates:
        marker = sentence[start:end]
        mapped = [reference_id for reference_id in reference_ids if reference_id in by_id]
        unresolved = [
            reference_id for reference_id in reference_ids if reference_id not in by_id
        ]
        if ambiguous:
            status = "ambiguous"
        elif unresolved and mapped:
            status = "partially_mapped"
        elif unresolved or not mapped:
            status = "unresolved"
        else:
            status = "mapped"
        if reason is None and status == "unresolved":
            if citation_format == "unsupported":
                reason = "The citation marker uses an unsupported or malformed numeric format."
            elif unresolved:
                reason = (
                    "Expected reference ID(s) are missing from the extracted "
                    f"bibliography: {', '.join(unresolved)}."
                )
            elif citation_format == "numeric_parenthetical":
                reason = "No extracted bibliography entry matches the parenthetical number."
        elif reason is None and status == "partially_mapped":
            reason = (
                "Some expected reference IDs are missing from the extracted bibliography: "
                f"{', '.join(unresolved)}."
            )
        elif reason is None and status == "ambiguous":
            if citation_format == "numeric_parenthetical":
                reason = (
                    "The parenthetical number has no bibliography match and may "
                    "be an ordinary value."
                )
            elif citation_format == "unsupported":
                reason = "The numeric marker uses a citation format that cannot be safely parsed."
            else:
                reason = "The citation marker could not be mapped confidently."
        extracted.append(
            {
                "citation_marker": marker,
                "reference_ids": reference_ids,
                "expected_reference_ids": reference_ids,
                "citation_format": citation_format,
                "mapping_status": status,
                "mapped_reference_ids": mapped,
                "unresolved_reference_ids": unresolved,
                "mapping_reason": reason,
            }
        )
    return extracted, false_positives


def build_citation_data(
    paragraphs: list[dict[str, Any]], references: list[dict[str, Any]]
) -> dict[str, Any]:
    """Create uniquely identified body sentences, citations, and mapping records."""
    sentences: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    citation_bearing_sentences: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    false_positive_citations: list[dict[str, Any]] = []
    has_author_year_style = _has_author_year_style(paragraphs, references)
    has_numbered_style = any(
        reference["reference_id"].isdigit() for reference in references
    )

    for paragraph in paragraphs:
        for sentence_text in split_sentences(paragraph["text"]):
            sentence_id = f"S{len(sentences) + 1:06d}"
            sentence = {
                "sentence_id": sentence_id,
                "text": sentence_text,
                "page_number": paragraph["page_number"],
                "paragraph_id": paragraph["paragraph_id"],
                "bbox": paragraph["bbox"],
                "segment_category": paragraph.get(
                    "segment_category", "scientific_content"
                ),
                "is_candidate_citation_bearing_statement": False,
            }
            sentences.append(sentence)
            detected_citations, false_positives = _sentence_citations(
                sentence_text,
                references,
                has_author_year_style,
                has_numbered_style,
            )
            false_positive_citations.extend(
                {
                    **false_positive,
                    "pdf_page_number": paragraph["page_number"],
                    "classification": "confirmed_false_positive",
                }
                for false_positive in false_positives
            )
            if not detected_citations:
                continue

            sentence["is_candidate_citation_bearing_statement"] = True
            citation_ids: list[str] = []
            for detected in detected_citations:
                citation_id = f"C{len(citations) + 1:06d}"
                citation_ids.append(citation_id)
                citation = {
                    "citation_id": citation_id,
                    **detected,
                    "associated_sentence_id": sentence_id,
                    "associated_sentence": sentence_text,
                    "surrounding_context": sentence_text,
                    "pdf_page_number": paragraph["page_number"],
                    "segment_category": sentence["segment_category"],
                }
                citations.append(citation)
                mappings.append(
                    {
                        "citation_id": citation_id,
                        "citation_marker": citation["citation_marker"],
                        "reference_ids": citation["reference_ids"],
                        "expected_reference_ids": citation[
                            "expected_reference_ids"
                        ],
                        "mapped_reference_ids": citation["mapped_reference_ids"],
                        "unresolved_reference_ids": citation[
                            "unresolved_reference_ids"
                        ],
                        "mapping_status": citation["mapping_status"],
                        "mapping_reason": citation["mapping_reason"],
                        "associated_sentence": sentence_text,
                        "pdf_page_number": paragraph["page_number"],
                        "segment_category": sentence["segment_category"],
                    }
                )
            citation_bearing_sentences.append(
                {
                    "sentence_id": sentence_id,
                    "sentence": sentence_text,
                    "page_number": paragraph["page_number"],
                    "paragraph_id": paragraph["paragraph_id"],
                    "segment_category": sentence["segment_category"],
                    "citation_ids": citation_ids,
                }
            )

    warnings: list[str] = []
    ambiguous_count = sum(
        citation["mapping_status"] == "ambiguous" for citation in citations
    )
    if ambiguous_count:
        warnings.append(
            f"{ambiguous_count} citation-like occurrence(s) remain ambiguous and "
            "were retained for review."
        )
    unresolved = [
        citation for citation in citations if citation["mapping_status"] != "mapped"
    ]
    if unresolved:
        warnings.append(
            f"{len(unresolved)} citation occurrence(s) are unresolved, partially "
            "mapped, or ambiguous."
        )
    if false_positive_citations:
        warnings.append(
            f"{len(false_positive_citations)} high-confidence non-citation "
            "year expression(s) were excluded; see the false-positive diagnostics."
        )

    logger.info(
        "Extracted %d sentences, %d citations, and %d references",
        len(sentences),
        len(citations),
        len(references),
    )
    return {
        "sentences": sentences,
        "citations": citations,
        "citation_bearing_sentences": citation_bearing_sentences,
        "citation_to_reference_mappings": mappings,
        "unresolved_citations": unresolved,
        "false_positive_citations": false_positive_citations,
        "warnings": warnings,
    }
