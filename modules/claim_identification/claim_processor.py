"""Stage 3A claim identification and atomic claim decomposition."""

from __future__ import annotations

import os
import hashlib
import json
import re
from typing import Any, Iterable

from modules.claim_identification.llm_service import (
    InvalidLLMResponseError,
    LLMClient,
    LLMUnavailableError,
    RateLimitError,
)
from modules.claim_identification.checkpoint import (
    configuration_key,
    checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)


IDENTIFICATION_SYSTEM_PROMPT = """You identify objectively verifiable scientific or factual assertions in research manuscript sentences.
Return only JSON.
Exclude acknowledgements, journal names, paper titles, section headings, author names, author affiliations, copyright notices, publication dates, and other publication metadata.
Apply this exclusion only when the text functions as metadata or presentation/administrative information. Do not exclude a genuine scientific claim merely because it contains an author name, paper title, journal name, date, heading word, or section label.
Exclude purely subjective opinions, future intentions, and generic non-factual prose.
Do not exclude factual background merely because it lacks citations.
Preserve study-specific facts and distinguish them from broader externally verifiable claims.
For each item, return:
{"items":[{"sentence_id":"...","status":"factual_candidate","claim_type":"externally_verifiable|study_specific","reason":"..."}]}
Use status "excluded" for non-factual items. Every input sentence ID must appear exactly once."""


DECOMPOSITION_SYSTEM_PROMPT = """You decompose each factual manuscript sentence into independently verifiable atomic claims.
Return only JSON.
Preserve every original numerical value, unit, population, outcome, causal relationship and qualifier.
Do not introduce information absent from the sentence.
Preserve the simple sentence unchanged for a single atomic claim.
Do not assume that every citation supports every claim.
For each item return:
{"items":[{"sentence_id":"...","atomic_claims":["claim text"]}]}
Every input sentence ID must appear exactly once."""


METADATA_FILTER_VERSION = "3A-rule-filter-v1"


def _rule_based_metadata_exclusion(
    sentence: dict[str, Any],
    stage2_result: dict[str, Any],
) -> str | None:
    """Conservative local metadata filtering before any LLM call."""
    text = re.sub(r"\s+", " ", str(sentence.get("text", ""))).strip()
    if not text:
        return "Empty or non-text sentence."

    segment_category = sentence.get("segment_category", "")
    metadata_categories = {
        "copyright_and_licensing",
        "author_affiliations",
        "correspondence",
        "publication_dates",
        "editor_and_reviewer_information",
        "acknowledgements",
        "funding_declaration",
        "conflict_of_interest_declaration",
        "ethics_declaration",
        "recommended_citation",
        "journal_details",
        "bibliography",
    }
    if segment_category in metadata_categories:
        return f"Stage 2 classified this as {segment_category} metadata."

    normalized = re.sub(r"[\u2010-\u2015]", "-", text).strip(" ,.;:")
    lowered = normalized.casefold()
    words = lowered.split()

    publication_metadata = stage2_result.get("publication_metadata", [])
    for item in publication_metadata:
        if not isinstance(item, dict):
            continue
        original = re.sub(r"\s+", " ", str(item.get("original_text", ""))).strip()
        if original and normalized.casefold() == re.sub(r"\s+", " ", original).strip(" ,.;:").casefold():
            return f"Exact Stage 2 publication metadata match ({item.get('segment_category', 'metadata')})."

    if re.search(
        r"(?i)^(copyright|received|revised|accepted|published|editor|"
        r"correspondence|licen[cs]e|funding|conflict of interest|"
        r"acknowledg(e)?ments?|data availability|ethics)",
        text,
    ):
        if re.match(r"(?i)^copyright\b", text):
            return "Copyright notice."
        return "Publication metadata label."

    if re.search(r"(?i)\b(?:doi|issn|isbn)\b\s*[:.]?", text):
        if len(words) <= 18:
            return "Identifier or publication metadata."

    if re.match(r"(?i)^journal(?:\s+of)?\b", text) or re.match(
        r"(?i)^proceedings\b", text
    ):
        if len(words) <= 8:
            return "Journal name or publication metadata."
    if lowered in {"diagnostics", "nature", "science", "the lancet"}:
        return "Journal name metadata."
    if re.match(
        r"(?i)^diagnostics\s+(?:18|19|20)\d{2}\b",
        text,
    ) and ";" in text:
        return "Journal citation metadata."

    if re.search(r"(?i)\b(?:university|department|institute|school|hospital|correspondence)\b", text):
        if len(words) <= 35:
            return "Author affiliation or institutional metadata."

    if re.search(r"(?i)^[\wÀ-ÖØ-öø-ÿ'’.-]+\s*(?:et\s+al\.)?(?:\s*,\s*[^\n]+)?$", text) and len(words) <= 8:
        document_metadata = stage2_result.get("document", {}).get("metadata", {})
        author = str(document_metadata.get("author", "")).strip()
        if author:
            author_tokens = [
                re.sub(r"\s+", " ", value).strip()
                for value in re.split(r"[;,&]|\band\b", author)
                if value.strip()
            ]
            if any(normalized.casefold() == value.strip().casefold() for value in author_tokens):
                return "Author name metadata."

    document_metadata = stage2_result.get("document", {}).get("metadata", {})
    title = str(document_metadata.get("title", "")).strip()
    if title:
        title_normalized = re.sub(r"[\u2010-\u2015]", "-", title).strip(" ,.;:")
        if normalized.casefold() == title_normalized.strip(" ,.;:").casefold():
            return "Document title metadata."

    if re.match(r"(?i)^\d+(?:\.\d+)*\s+[A-Za-z][A-Za-z0-9 &'()/,-]{0,80}$", text):
        if len(words) <= 12:
            return "Numbered section heading."
    if re.match(r"(?i)^section\s+\d+(?:\.\d+)*\b", text):
        if len(words) <= 15:
            return "Section heading."

    known_headings = {
        "abstract", "keywords", "introduction", "background", "methods",
        "materials and methods", "results", "discussion", "conclusion",
        "conclusions", "references", "bibliography", "acknowledgements",
        "acknowledgments",
    }
    if lowered.strip(" .:") in known_headings:
        return "Section heading."

    return None


def _chunks(values: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _citations_for_sentence(stage2_result: dict[str, Any], sentence_id: str) -> tuple[list[str], list[str]]:
    sentence_citations = [
        citation
        for citation in stage2_result.get("citations", [])
        if citation.get("associated_sentence_id") == sentence_id
    ]
    markers = list(dict.fromkeys(
        citation["citation_marker"] for citation in sentence_citations
    ))
    reference_ids = list(dict.fromkeys(
        reference_id
        for citation in sentence_citations
        for reference_id in citation.get("reference_ids", [])
    ))
    return markers, reference_ids


def _batch_size() -> int:
    try:
        return max(1, int(os.getenv("CITEGUARD_LLM_BATCH_SIZE", "10")))
    except ValueError:
        return 10


def process_claims(
    stage2_result: dict[str, Any],
    llm: LLMClient,
    batch_size: int | None = None,
    sentence_limit: int | None = None,
    source_sha256: str = "",
    checkpoint_directory: Any | None = None,
) -> dict[str, Any]:
    """Run Stage 3A without modifying the supplied Stage 2 structures."""
    all_sentences = stage2_result.get("sentences", [])
    sentences = all_sentences[:sentence_limit] if sentence_limit else all_sentences
    batch_size = batch_size or _batch_size()
    warnings: list[str] = []
    identification_results: dict[str, dict[str, Any]] = {}
    factual_candidates: list[dict[str, Any]] = []
    rule_exclusions: dict[str, str] = {}
    for sentence in sentences:
        reason = _rule_based_metadata_exclusion(sentence, stage2_result)
        if reason:
            rule_exclusions[sentence["sentence_id"]] = reason
            identification_results[sentence["sentence_id"]] = {
                "sentence_id": sentence["sentence_id"],
                "status": "excluded",
                "claim_type": None,
                "reason": f"Rule-based metadata filter: {reason}",
                "exclusion_source": "rule_based",
            }
    checkpoint = None
    checkpoint_file = None
    if source_sha256 and checkpoint_directory:
        key = configuration_key(
            source_sha256,
            getattr(llm, "provider", "unknown"),
            getattr(llm, "model", "unknown"),
            getattr(getattr(llm, "config", None), "base_url", ""),
            batch_size,
            sentence_limit,
            METADATA_FILTER_VERSION,
        )
        checkpoint_file = checkpoint_path(checkpoint_directory, key)
        checkpoint = load_checkpoint(checkpoint_file) or {
            "cache_key": key,
            "source_sha256": source_sha256,
            "provider": getattr(llm, "provider", "unknown"),
            "model": getattr(llm, "model", "unknown"),
            "batch_size": batch_size,
            "pilot_sentence_limit": sentence_limit,
            "identification_batches": {},
            "decomposition_batches": {},
            "identification_results": {},
            "atomic_claims": [],
        }

    sentence_payload = [
        {"sentence_id": sentence["sentence_id"], "text": sentence["text"]}
        for sentence in sentences
        if sentence["sentence_id"] not in rule_exclusions
    ]
    quota_exhausted = False
    unprocessed_sentence_ids: list[str] = []
    identification_failed_ids: list[str] = []
    decomposition_failed_ids: list[str] = []
    recovered_temporary_errors: list[str] = []
    completed_batches = 0
    logical_api_requests = 0
    if checkpoint:
        identification_results.update(checkpoint.get("identification_results", {}))
        for sentence_id in rule_exclusions:
            identification_results.pop(sentence_id, None)
            identification_results[sentence_id] = {
                "sentence_id": sentence_id,
                "status": "excluded",
                "claim_type": None,
                "reason": f"Rule-based metadata filter: {rule_exclusions[sentence_id]}",
                "exclusion_source": "rule_based",
            }
    for batch in _chunks(sentence_payload, batch_size):
        batch_key = hashlib.sha256(
            json.dumps(batch, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        cached_items = (
            checkpoint.get("identification_batches", {}).get(batch_key)
            if checkpoint else None
        )
        if cached_items is not None:
            items = cached_items
        else:
            logical_api_requests += 1
            try:
                response = llm.generate_json(
                    IDENTIFICATION_SYSTEM_PROMPT,
                    'Return JSON with an "items" array. Input: '
                    + json.dumps({"sentences": batch}, ensure_ascii=False),
                )
                items = response.get("items") if isinstance(response, dict) else None
            except (LLMUnavailableError, InvalidLLMResponseError) as error:
                warning = str(error)
                if warning not in warnings:
                    warnings.append(warning)
                identification_failed_ids.extend(
                    item["sentence_id"] for item in batch
                )
                unprocessed_sentence_ids.extend(
                    item["sentence_id"] for item in batch
                )
                if isinstance(error, RateLimitError):
                    quota_exhausted = True
                    break
                continue
        try:
            if not isinstance(items, list):
                raise InvalidLLMResponseError(
                    "Claim identification response must contain an items array."
                )
            by_id = {item.get("sentence_id"): item for item in items if isinstance(item, dict)}
            expected_ids = {item["sentence_id"] for item in batch}
            if set(by_id) != expected_ids:
                raise InvalidLLMResponseError(
                    "Claim identification response did not cover every sentence exactly once."
                )
            for item in items:
                sentence_id = item["sentence_id"]
                status = item.get("status")
                claim_type = item.get("claim_type")
                if status not in ("factual_candidate", "excluded"):
                    raise InvalidLLMResponseError(
                        "Claim identification status must be factual_candidate or excluded."
                    )
                if status == "factual_candidate" and claim_type not in (
                    "externally_verifiable",
                    "study_specific",
                ):
                    raise InvalidLLMResponseError(
                        "A factual candidate must specify externally_verifiable or study_specific."
                    )
                identification_results[sentence_id] = {
                    "sentence_id": sentence_id,
                    "status": status,
                    "claim_type": claim_type if status == "factual_candidate" else None,
                    "reason": str(item.get("reason", "")).strip(),
                }
            if checkpoint:
                checkpoint["identification_batches"][batch_key] = items
                checkpoint["identification_results"] = identification_results
                save_checkpoint(checkpoint_file, checkpoint)
            completed_batches += 1
        except (LLMUnavailableError, InvalidLLMResponseError) as error:
            warning = str(error)
            if warning not in warnings:
                warnings.append(warning)
            identification_failed_ids.extend(
                item["sentence_id"] for item in batch
                if item["sentence_id"] not in identification_failed_ids
            )
            unprocessed_sentence_ids.extend(item["sentence_id"] for item in batch)
            if isinstance(error, RateLimitError):
                quota_exhausted = True
                break

    if identification_results:
        factual_candidates = [
            sentence
            for sentence in sentences
            if identification_results.get(sentence["sentence_id"], {}).get("status")
            == "factual_candidate"
        ]

    atomic_claims: list[dict[str, Any]] = (
        checkpoint.get("atomic_claims", []) if checkpoint else []
    )
    atomic_claims = [
        claim for claim in atomic_claims
        if claim.get("original_sentence_id") not in rule_exclusions
    ]
    if factual_candidates:
        for batch in _chunks(
                [
                    {"sentence_id": sentence["sentence_id"], "text": sentence["text"]}
                    for sentence in factual_candidates
                ],
                batch_size,
            ):
            batch_key = hashlib.sha256(
                json.dumps(batch, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            cached_items = (
                checkpoint.get("decomposition_batches", {}).get(batch_key)
                if checkpoint else None
            )
            try:
                if cached_items is not None:
                    items = cached_items
                else:
                    logical_api_requests += 1
                    response = llm.generate_json(
                        DECOMPOSITION_SYSTEM_PROMPT,
                        'Return JSON with an "items" array. Input: '
                        + json.dumps({"sentences": batch}, ensure_ascii=False),
                    )
                    items = response.get("items") if isinstance(response, dict) else None
                if not isinstance(items, list):
                    raise InvalidLLMResponseError(
                        "Atomic claim decomposition response must contain an items array."
                    )
                expected_ids = {item["sentence_id"] for item in batch}
                by_id = {
                    item.get("sentence_id"): item
                    for item in items
                    if isinstance(item, dict)
                }
                if set(by_id) != expected_ids or len(items) != len(expected_ids):
                    raise InvalidLLMResponseError(
                        "Atomic claim decomposition did not cover every candidate exactly once."
                    )
                if cached_items is not None:
                    completed_batches += 1
                    continue
                for item in items:
                    sentence_id = item["sentence_id"]
                    claim_texts = item.get("atomic_claims")
                    if not isinstance(claim_texts, list) or not claim_texts:
                        raise InvalidLLMResponseError(
                            "atomic_claims must be a non-empty array of strings."
                        )
                    if any(not isinstance(text, str) or not text.strip() for text in claim_texts):
                        raise InvalidLLMResponseError(
                            "Every atomic claim text must be a non-empty string."
                        )
                    sentence = next(
                        (value for value in factual_candidates
                         if value["sentence_id"] == sentence_id),
                        None,
                    )
                    if sentence is None:
                        raise InvalidLLMResponseError(
                            "The decomposition referenced an unknown sentence."
                        )
                    markers, reference_ids = _citations_for_sentence(
                        stage2_result, sentence_id
                    )
                    identification = identification_results[sentence_id]
                    for claim_text in claim_texts:
                        atomic_claims.append(
                            {
                                "atomic_claim_id": f"AC{len(atomic_claims) + 1:06d}",
                                "original_sentence_id": sentence_id,
                                "original_sentence": sentence["text"],
                                "atomic_claim_text": claim_text.strip(),
                                "page_number": sentence["page_number"],
                                "paragraph_id": sentence["paragraph_id"],
                                "original_citation_markers": markers,
                                "candidate_reference_ids": reference_ids,
                                "claim_identification_status": "factual_candidate",
                                "claim_type": identification["claim_type"],
                                "processing_warnings": [],
                            }
                        )
                if checkpoint:
                    checkpoint["decomposition_batches"][batch_key] = items
                    checkpoint["atomic_claims"] = atomic_claims
                    save_checkpoint(checkpoint_file, checkpoint)
                completed_batches += 1
            except (LLMUnavailableError, InvalidLLMResponseError) as error:
                warning = str(error)
                if warning not in warnings:
                    warnings.append(warning)
                decomposition_failed_ids.extend(
                    item["sentence_id"] for item in batch
                    if item["sentence_id"] not in decomposition_failed_ids
                )
                unprocessed_sentence_ids.extend(
                    item["sentence_id"] for item in batch
                    if item["sentence_id"] not in unprocessed_sentence_ids
                )
                if isinstance(error, RateLimitError):
                    quota_exhausted = True
                    break

    identification: list[dict[str, Any]] = []
    for sentence in sentences:
        result = identification_results.get(sentence["sentence_id"])
        if result:
            identification.append(
                {
                    **result,
                    "original_sentence": sentence["text"],
                    "page_number": sentence["page_number"],
                    "paragraph_id": sentence["paragraph_id"],
                    "original_citation_markers":
                        _citations_for_sentence(
                            stage2_result, sentence["sentence_id"]
                        )[0],
                    "candidate_reference_ids":
                        _citations_for_sentence(
                            stage2_result, sentence["sentence_id"]
                        )[1],
                }
            )

    factual_count = sum(
        item["status"] == "factual_candidate" for item in identification
    )
    excluded_count = sum(item["status"] == "excluded" for item in identification)
    for item in sentence_payload:
        if item["sentence_id"] not in identification_results:
            if item["sentence_id"] not in unprocessed_sentence_ids:
                unprocessed_sentence_ids.append(item["sentence_id"])
    unique_unprocessed = list(dict.fromkeys(unprocessed_sentence_ids))
    sentences_attempted = len(sentences)
    sentences_successfully_analysed = len(identification_results)
    sentences_failed = sentences_attempted - sentences_successfully_analysed
    remaining_sentences = len(
        [
            item for item in sentence_payload
            if item["sentence_id"] not in identification_results
        ]
    )
    configured_provider = getattr(llm, "provider", "unknown")
    configured_model = getattr(llm, "model", "unknown")
    used_provider = (
        getattr(llm, "last_used_provider", configured_provider)
        if completed_batches > 0
        else None
    )
    used_model = (
        getattr(llm, "last_used_model", configured_model)
        if completed_batches > 0
        else None
    )
    return {
        "schema_version": "3A.1",
        "provider": used_provider or configured_provider,
        "model": used_model or configured_model,
        "configured_provider": configured_provider,
        "configured_model": configured_model,
        "llm_actually_used": bool(completed_batches > 0 and logical_api_requests > 0 or used_provider),
        "fallback_events": list(getattr(llm, "fallback_events", [])),
        "batch_size": batch_size,
        "pilot_mode": sentence_limit is not None,
        "pilot_sentence_limit": sentence_limit,
        "sentences_attempted": sentences_attempted,
        "sentences_successfully_analysed": sentences_successfully_analysed,
        "sentences_failed": sentences_failed,
        "identification_failed_sentence_ids":
            list(dict.fromkeys(identification_failed_ids)),
        "decomposition_failed_sentence_ids":
            list(dict.fromkeys(decomposition_failed_ids)),
        "recovered_temporary_error_count":
            getattr(llm, "recovered_temporary_errors", 0),
        "logical_api_requests": logical_api_requests,
        "completed_batches": completed_batches,
        "remaining_sentences": remaining_sentences,
        "sentences_analyzed": len(sentences),
        "factual_candidate_sentences": factual_count,
        "excluded_sentences": excluded_count,
        "atomic_claim_count": len(atomic_claims),
        "partial_processing": bool(unique_unprocessed),
        "processed_sentence_ids": [
            item["sentence_id"]
            for item in sentence_payload
            if item["sentence_id"] in identification_results
        ],
        "unprocessed_sentence_ids": unique_unprocessed,
        "quota_exhausted": quota_exhausted,
        "cache_hits": getattr(llm, "cache_hits", 0),
        "identification_results": identification,
        "atomic_claims": atomic_claims,
        "processing_warnings": warnings,
    }
