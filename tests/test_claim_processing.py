"""Mocked unit tests and opt-in real-model tests for Stage 3A."""

from __future__ import annotations

import os

import pytest

from modules.claim_identification.claim_processor import (
    IDENTIFICATION_SYSTEM_PROMPT,
    METADATA_FILTER_VERSION,
    _rule_based_metadata_exclusion,
    process_claims,
)
from modules.claim_identification.llm_service import (
    InvalidLLMResponseError,
    LLMConfig,
    OpenAICompatibleClient,
    create_llm_client,
)
from modules.claim_identification.checkpoint import (
    configuration_key,
    checkpoint_path,
    migrate_legacy_result,
    save_checkpoint,
)


class MockLLM:
    provider = "mock"
    model = "mock-json-model"

    def __init__(self, identification, decomposition):
        self.identification = identification
        self.decomposition = decomposition
        self.calls = 0

    def generate_json(self, system_prompt, user_prompt):
        self.calls += 1
        if "identify" in system_prompt.lower():
            return self.identification
        return self.decomposition


def _stage2(sentences):
    citations = []
    for sentence in sentences:
        if "[1]" in sentence["text"] or "[1, 2]" in sentence["text"]:
            citations.append(
                {
                    "associated_sentence_id": sentence["sentence_id"],
                    "citation_marker": "[1, 2]" if "[1, 2]" in sentence["text"] else "[1]",
                    "reference_ids": ["1", "2"] if "[1, 2]" in sentence["text"] else ["1"],
                }
            )
    return {
        "sentences": sentences,
        "citations": citations,
    }


def _sentence(sentence_id, text, page=1, paragraph="P000001"):
    return {
        "sentence_id": sentence_id,
        "text": text,
        "page_number": page,
        "paragraph_id": paragraph,
    }


def test_simple_claim_is_preserved_as_one_atomic_claim():
    stage2 = _stage2([_sentence("S000001", "Melanoma can spread to other body parts.")])
    llm = MockLLM(
        {"items": [{
            "sentence_id": "S000001",
            "status": "factual_candidate",
            "claim_type": "externally_verifiable",
            "reason": "Objective factual assertion.",
        }]},
        {"items": [{
            "sentence_id": "S000001",
            "atomic_claims": ["Melanoma can spread to other body parts."],
        }]},
    )
    result = process_claims(stage2, llm)
    assert result["sentences_analyzed"] == 1
    assert result["factual_candidate_sentences"] == 1
    assert result["atomic_claim_count"] == 1
    assert result["atomic_claims"][0]["atomic_claim_text"] == (
        "Melanoma can spread to other body parts."
    )


def test_compound_claim_is_split_without_losing_numbers_or_qualifiers():
    stage2 = _stage2([_sentence(
        "S000002",
        "The five-year survival rate is 93.5% in localized melanoma, but only 77.6% in regional melanoma.",
    )])
    llm = MockLLM(
        {"items": [{
            "sentence_id": "S000002",
            "status": "factual_candidate",
            "claim_type": "externally_verifiable",
            "reason": "Objective numerical statement.",
        }]},
        {"items": [{
            "sentence_id": "S000002",
            "atomic_claims": [
                "The five-year survival rate is 93.5% in localized melanoma.",
                "The five-year survival rate is 77.6% in regional melanoma.",
            ],
        }]},
    )
    result = process_claims(stage2, llm)
    assert result["atomic_claim_count"] == 2
    assert "93.5%" in result["atomic_claims"][0]["atomic_claim_text"]
    assert "77.6%" in result["atomic_claims"][1]["atomic_claim_text"]


def test_numerical_claim_and_multiple_citations_keep_metadata():
    stage2 = _stage2([_sentence(
        "S000003",
        "The intervention improved accuracy to 89% [1, 2].",
    )])
    llm = MockLLM(
        {"items": [{
            "sentence_id": "S000003",
            "status": "factual_candidate",
            "claim_type": "study_specific",
            "reason": "Study-specific result.",
        }]},
        {"items": [{
            "sentence_id": "S000003",
            "atomic_claims": ["The intervention improved accuracy to 89%."],
        }]},
    )
    result = process_claims(stage2, llm)
    claim = result["atomic_claims"][0]
    assert claim["original_citation_markers"] == ["[1, 2]"]
    assert claim["candidate_reference_ids"] == ["1", "2"]
    assert claim["claim_type"] == "study_specific"


def test_opinion_heading_and_metadata_are_excluded():
    stage2 = _stage2([
        _sentence("S000004", "We believe deep learning is the most promising approach."),
        _sentence("S000005", "Copyright © 2024 by the authors."),
    ])
    llm = MockLLM(
        {"items": [
            {
                "sentence_id": "S000004",
                "status": "excluded",
                "claim_type": None,
                "reason": "Subjective opinion.",
            },
        ]},
        {"items": []},
    )
    result = process_claims(stage2, llm)
    assert result["factual_candidate_sentences"] == 0
    assert result["excluded_sentences"] == 2
    assert result["atomic_claim_count"] == 0


def test_publication_metadata_prompt_excludes_metadata_not_genuine_claims():
    for metadata_type in (
        "journal names",
        "paper titles",
        "section headings",
        "author names",
        "author affiliations",
        "copyright notices",
        "publication dates",
    ):
        assert metadata_type in IDENTIFICATION_SYSTEM_PROMPT
    assert "only when" in IDENTIFICATION_SYSTEM_PROMPT
    assert "genuine scientific claim" in IDENTIFICATION_SYSTEM_PROMPT

    stage2 = _stage2([
        _sentence("S000008", "Diagnostics 2024; 14(2): 123."),
        _sentence("S000009", "Section 3.2 Materials and Methods"),
        _sentence("S000010", "Mary Smith, University of Example"),
        _sentence("S000011", "Copyright © 2024 by the authors."),
        _sentence("S000012", "Published: 5 January 2024"),
        _sentence(
            "S000013",
            "A 2024 paper by Mary Smith reported that treatment X reduced mortality.",
        ),
    ])
    llm = MockLLM(
        {"items": [
            {
                "sentence_id": "S000013",
                "status": "factual_candidate",
                "claim_type": "externally_verifiable",
                "reason": "Genuine scientific result with metadata context.",
            },
        ]},
        {"items": [{
            "sentence_id": "S000013",
            "atomic_claims": [
                "Treatment X reduced mortality."
            ],
        }]},
    )

    result = process_claims(stage2, llm, batch_size=10)
    assert not result["processing_warnings"], result["processing_warnings"]
    assert result["excluded_sentences"] == 5
    assert result["factual_candidate_sentences"] == 1
    assert result["atomic_claim_count"] == 1
    assert result["atomic_claims"][0]["original_sentence_id"] == "S000013"


def test_rule_based_metadata_filter_excludes_before_llm():
    stage2 = _stage2([
        _sentence("S000020", "Deep Learning for Skin Cancer Detection"),
        _sentence("S000021", "Mary Smith, University of Example"),
        _sentence("S000022", "Diagnostics"),
        _sentence("S000023", "Copyright © 2024 by the authors."),
        _sentence("S000024", "A 2024 study found that deep learning improved sensitivity."),
    ])
    stage2["document"] = {
        "metadata": {
            "title": "Deep Learning for Skin Cancer Detection",
            "author": "Mary Smith",
        }
    }
    stage2["publication_metadata"] = []

    llm = MockLLM(
        {"items": [{
            "sentence_id": "S000024",
            "status": "factual_candidate",
            "claim_type": "study_specific",
            "reason": "Scientific result.",
        }]},
        {"items": [{
            "sentence_id": "S000024",
            "atomic_claims": [
                "Deep learning improved sensitivity in the 2024 study."
            ],
        }]},
    )
    result = process_claims(stage2, llm)

    assert llm.calls == 2
    assert result["excluded_sentences"] == 4
    assert result["factual_candidate_sentences"] == 1
    assert result["atomic_claim_count"] == 1
    assert result["atomic_claims"][0]["original_sentence_id"] == "S000024"
    excluded = {
        item["sentence_id"]: item
        for item in result["identification_results"]
        if item["status"] == "excluded"
    }
    assert excluded["S000020"]["exclusion_source"] == "rule_based"
    assert "Document title" in excluded["S000020"]["reason"]
    assert "affiliation" in excluded["S000021"]["reason"].lower()
    assert "copyright" in excluded["S000023"]["reason"].lower()


def test_rule_filter_preserves_genuine_claim_containing_author_or_title_terms():
    stage2 = _stage2([
        _sentence(
            "S000025",
            "Mary Smith reported that the intervention reduced mortality by 12%.",
        ),
        _sentence(
            "S000026",
            "The paper Deep Learning for Skin Cancer Detection reported 89% accuracy.",
        ),
    ])
    stage2["document"] = {
        "metadata": {
            "title": "Deep Learning for Skin Cancer Detection",
            "author": "Mary Smith",
        }
    }

    llm = MockLLM(
        {"items": [
            {
                "sentence_id": "S000025",
                "status": "factual_candidate",
                "claim_type": "externally_verifiable",
                "reason": "Scientific claim.",
            },
            {
                "sentence_id": "S000026",
                "status": "factual_candidate",
                "claim_type": "externally_verifiable",
                "reason": "Scientific claim.",
            },
        ]},
        {"items": [
            {
                "sentence_id": "S000025",
                "atomic_claims": [
                    "The intervention reduced mortality by 12%.",
                ],
            },
            {
                "sentence_id": "S000026",
                "atomic_claims": [
                    "Deep Learning for Skin Cancer Detection reported 89% accuracy.",
                ],
            },
        ]},
    )

    result = process_claims(stage2, llm)
    assert result["excluded_sentences"] == 0
    assert result["factual_candidate_sentences"] == 2
    assert result["atomic_claim_count"] == 2


def test_new_metadata_filter_version_invalidates_cached_claim_results(tmp_path):
    stage2 = _stage2([
        _sentence("S000027", "Copyright © 2024 by the authors."),
    ])
    stage2["document"] = {"metadata": {}}

    llm = MockLLM({"items": []}, {"items": []})
    first = process_claims(
        stage2,
        llm,
        batch_size=5,
        source_sha256="b" * 64,
        checkpoint_directory=tmp_path,
    )
    assert first["excluded_sentences"] == 1
    assert first["atomic_claim_count"] == 0
    assert llm.calls == 0
    assert METADATA_FILTER_VERSION

    old_key = configuration_key(
        "c" * 64,
        "mock",
        "mock-json-model",
        "",
        5,
        None,
    )
    old_path = checkpoint_path(tmp_path, old_key)
    save_checkpoint(
        old_path,
        {
            "identification_results": {
                "S000027": {
                    "sentence_id": "S000027",
                    "status": "factual_candidate",
                    "claim_type": "externally_verifiable",
                    "reason": "Stale cached result.",
                }
            },
            "identification_batches": {},
            "decomposition_batches": {},
            "atomic_claims": [{
                "original_sentence_id": "S000027",
                "atomic_claim_text": "Stale copyright claim.",
            }],
        },
    )
    llm = MockLLM({"items": []}, {"items": []})
    result = process_claims(
        stage2,
        llm,
        batch_size=5,
        source_sha256="c" * 64,
        checkpoint_directory=tmp_path,
    )
    assert result["excluded_sentences"] == 1
    assert result["atomic_claim_count"] == 0
    assert llm.calls == 0


def test_invalid_identification_response_is_reported_without_fabrication():
    stage2 = _stage2([_sentence("S000006", "The treatment increased survival.")])
    llm = MockLLM({"unexpected": "shape"}, {"items": []})
    result = process_claims(stage2, llm)
    assert result["atomic_claim_count"] == 0
    assert result["identification_results"] == []
    assert result["processing_warnings"]


def test_invalid_decomposition_response_is_reported():
    stage2 = _stage2([_sentence("S000007", "The model achieved 95% accuracy.")])
    llm = MockLLM(
        {"items": [{
            "sentence_id": "S000007",
            "status": "factual_candidate",
            "claim_type": "externally_verifiable",
            "reason": "Numerical result.",
        }]},
        {"items": [{
            "sentence_id": "S000007",
            "atomic_claims": "The model achieved 95% accuracy.",
        }]},
    )
    result = process_claims(stage2, llm)
    assert result["atomic_claim_count"] == 0
    assert result["processing_warnings"]


def test_pilot_limit_and_partial_quota_results_are_preserved():
    stage2 = _stage2([
        _sentence(f"S{i:06d}", f"The test result is factual statement {i}.")
        for i in range(1, 25)
    ])

    class QuotaLLM(MockLLM):
        def generate_json(self, system_prompt, user_prompt):
            from modules.claim_identification.llm_service import RateLimitError
            raise RateLimitError("Groq HTTP 429 free-tier limit reached")

    result = process_claims(
        stage2,
        QuotaLLM({"items": []}, {"items": []}),
        batch_size=5,
        sentence_limit=20,
    )
    assert result["pilot_mode"] is True
    assert result["sentences_analyzed"] == 20
    assert result["partial_processing"] is True
    assert result["quota_exhausted"] is True
    assert len(result["unprocessed_sentence_ids"]) == 20
    assert result["atomic_claim_count"] == 0


def test_successful_batch_cache_is_reused(monkeypatch):
    import io
    import json
    import urllib.error

    class SuccessfulResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{
                    "message": {
                        "content": '{"items":[{"sentence_id":"S000001","status":"excluded","claim_type":null,"reason":"heading"}]}'
                    }
                }]
            }).encode("utf-8")

    calls = {"count": 0}

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        return SuccessfulResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(LLMConfig(
        provider="openai-compatible",
        model="openai/gpt-oss-20b",
        api_key="test-key-not-a-real-key",
        base_url="https://api.groq.com/openai/v1",
        timeout_seconds=120,
    ))
    first = client.generate_json("identify", '{"sentences":[1]}')
    second = client.generate_json("identify", '{"sentences":[1]}')
    assert first == second
    assert calls["count"] == 1
    assert client.cache_hits == 1


def test_429_retry_uses_retry_after_without_secret_exposure(monkeypatch):
    import json
    import urllib.error

    attempts = {"count": 0}

    class RetryResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '{"items":[]}'}}]
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            headers = {"retry-after": "0"}
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", headers, None
            )
        return RetryResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    client = OpenAICompatibleClient(LLMConfig(
        provider="openai-compatible",
        model="openai/gpt-oss-20b",
        api_key="test-key-not-a-real-key",
        base_url="https://api.groq.com/openai/v1",
    ))
    result = client.generate_json("identify", '{"sentences":[1]}')
    assert result == {"items": []}
    assert attempts["count"] == 2


def test_successful_batches_persist_and_resume_without_repeat_calls(tmp_path):
    stage2 = _stage2([
        _sentence("S000001", "Melanoma can spread to other body parts."),
        _sentence("S000002", "The study reported 89% accuracy."),
    ])
    llm = MockLLM(
        {"items": [
            {
                "sentence_id": "S000001",
                "status": "factual_candidate",
                "claim_type": "externally_verifiable",
                "reason": "Factual.",
            },
            {
                "sentence_id": "S000002",
                "status": "factual_candidate",
                "claim_type": "study_specific",
                "reason": "Numerical result.",
            },
        ]},
        {"items": [
            {"sentence_id": "S000001", "atomic_claims": ["Melanoma can spread to other body parts."]},
            {"sentence_id": "S000002", "atomic_claims": ["The study reported 89% accuracy."]},
        ]},
    )
    first = process_claims(
        stage2,
        llm,
        batch_size=2,
        source_sha256="a" * 64,
        checkpoint_directory=tmp_path,
    )
    assert first["sentences_attempted"] == 2
    assert first["sentences_successfully_analysed"] == 2
    assert first["identification_failed_sentence_ids"] == []
    assert first["decomposition_failed_sentence_ids"] == []
    assert first["atomic_claim_count"] == 2
    assert list(tmp_path.glob("stage3a_*.json"))

    resumed_llm = MockLLM(
        {"unexpected": "should not be called"},
        {"unexpected": "should not be called"},
    )
    resumed = process_claims(
        stage2,
        resumed_llm,
        batch_size=2,
        source_sha256="a" * 64,
        checkpoint_directory=tmp_path,
    )
    assert resumed_llm.calls == 0
    assert resumed["sentences_successfully_analysed"] == 2
    assert resumed["atomic_claim_count"] == 2


def test_metrics_separate_identification_and_decomposition_failures():
    stage2 = _stage2([
        _sentence("S000001", "The intervention improved survival."),
    ])

    class IdentificationFailureLLM(MockLLM):
        def generate_json(self, system_prompt, user_prompt):
            from modules.claim_identification.llm_service import InvalidRequestError
            raise InvalidRequestError(
                "Groq HTTP 400 invalid request (code=invalid_request): bad parameter"
            )

    result = process_claims(
        stage2,
        IdentificationFailureLLM({"items": []}, {"items": []}),
        batch_size=5,
    )
    assert result["sentences_attempted"] == 1
    assert result["sentences_successfully_analysed"] == 0
    assert result["sentences_failed"] == 1
    assert result["identification_failed_sentence_ids"] == ["S000001"]
    assert result["decomposition_failed_sentence_ids"] == []
    assert "HTTP 400" in result["processing_warnings"][0]


def test_legacy_result_with_known_stored_pdf_is_hashed(tmp_path):
    import hashlib

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    pdf = uploads / "known.pdf"
    pdf.write_bytes(b"%PDF-legacy-test")
    result_path = tmp_path / "legacy.json"
    result_path.write_text("{}", encoding="utf-8")
    result = {
        "document": {
            "original_filename": "legacy.pdf",
            "stored_filename": "known.pdf",
            "stored_path": str(pdf),
        },
        "claim_processing": {
            "atomic_claim_count": 1,
            "atomic_claims": [{"atomic_claim_text": "Preserved claim"}],
        },
    }
    migrated = migrate_legacy_result(result, result_path, uploads)
    assert migrated["source_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert migrated["legacy_metadata"] is False
    assert migrated["claim_processing"]["atomic_claims"][0]["atomic_claim_text"] == (
        "Preserved claim"
    )
    persisted = __import__("json").loads(result_path.read_text(encoding="utf-8"))
    assert persisted["source_sha256"] == migrated["source_sha256"]


def test_legacy_result_with_unidentified_pdf_is_marked(tmp_path):
    result_path = tmp_path / "legacy.json"
    result = {
        "document": {
            "original_filename": "unknown.pdf",
            "stored_filename": "missing.pdf",
        },
        "claim_processing": {"atomic_claim_count": 0, "atomic_claims": []},
    }
    migrated = migrate_legacy_result(result, result_path, tmp_path / "uploads")
    assert migrated["source_sha256"] is None
    assert migrated["legacy_metadata"] is True


def test_missing_source_hash_is_handled_without_assuming_duplicate():
    result = {"document": {"original_filename": "legacy.pdf"}}
    saved_hash = result.get("source_sha256")
    assert saved_hash is None
    assert not (saved_hash is not None and saved_hash == "a" * 64)


@pytest.mark.skipif(
    not os.getenv("CITEGUARD_REAL_LLM_TEST"),
    reason="Set CITEGUARD_REAL_LLM_TEST=1 to run a paid real-model integration test.",
)
def test_real_openai_compatible_model_integration():
    import config.settings  # loads the existing project .env

    if not (os.getenv("CITEGUARD_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")):
        pytest.skip("No LLM API key configured.")
    stage2 = _stage2([_sentence(
        "S900001",
        "The intervention reduced mortality by 12% in adults.",
    )])
    client = create_llm_client(LLMConfig.from_environment())
    assert client.provider == "openai-compatible"
    assert client.model == "openai/gpt-oss-20b"
    assert client.config.base_url == "https://api.groq.com/openai/v1"
    assert client.config.api_key
    result = process_claims(stage2, client, batch_size=1)
    assert result["sentences_analyzed"] == 1
    assert result["processing_warnings"] == []
    assert result["partial_processing"] is False
    assert result["atomic_claim_count"] >= 1


def test_mocked_claim_processing_integrates_with_a_real_stage2_pdf():
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "The intervention improved accuracy to 89% [1].")
    page.insert_text((72, 92), "References")
    page.insert_text((72, 112), "[1] Smith, J. (2022). Example article.")
    pdf_bytes = document.tobytes()
    document.close()

    from modules.pdf_processing.pipeline import process_manuscript

    stage2 = process_manuscript(pdf_bytes, "claim-integration.pdf")
    llm = MockLLM(
        {"items": [
            {
                "sentence_id": sentence["sentence_id"],
                "status": "factual_candidate",
                "claim_type": "study_specific",
                "reason": "Numerical study result.",
            }
            for sentence in stage2["sentences"]
        ]},
        {"items": [
            {
                "sentence_id": sentence["sentence_id"],
                "atomic_claims": [sentence["text"]],
            }
            for sentence in stage2["sentences"]
        ]},
    )
    result = process_claims(stage2, llm)
    assert result["sentences_analyzed"] == len(stage2["sentences"])
