"""Regression tests ensuring Stage 3A and Verification share consistent ProviderManager behavior."""

from __future__ import annotations

import pytest

from modules.claim_identification.claim_processor import process_claims
from modules.llm_provider.model_config import ProviderConfig, ProviderStackConfig
from modules.llm_provider.provider_manager import ProviderManager
from modules.llm_provider.providers.openai_compat import ProviderCallError
from modules.pipeline import run_verification_pipeline


class _StubAdapter:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def generate_json(self, sys_p, user_p):
        self.calls += 1
        out = self.handler(self.calls, sys_p, user_p)
        if isinstance(out, Exception):
            raise out
        return out


def _stage2():
    return {
        "document": {"original_filename": "u.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {"sentence_id": "S1", "text": "Model X achieved 98% accuracy [1].", "page_number": 1, "paragraph_id": "P1"}
        ],
        "citations": [
            {"associated_sentence_id": "S1", "citation_marker": "[1]", "reference_ids": ["1"], "mapped_reference_ids": ["1"], "mapping_status": "mapped"}
        ],
        "references": [{"reference_id": "1", "title": "Model X", "original_text": "[1] Model X"}],
        "publication_metadata": [],
    }


def _make_stack(primary_name, primary_model, fb_name, fb_model):
    return ProviderStackConfig(
        primary=ProviderConfig(provider=primary_name, model=primary_model, api_key="k1", base_url="https://p1.invalid/v1"),
        fallbacks=(
            ProviderConfig(provider=fb_name, model=fb_model, api_key="k2", base_url="https://p2.invalid/v1", is_fallback=True, is_free_tier_safe=True),
        ),
        allow_paid_fallback=False,
    )


@pytest.mark.parametrize(
    ("primary", "p_model", "fallback", "f_model", "err_class", "status_code"),
    [
        ("groq", "openai/gpt-oss-20b", "google", "gemini-2.0-flash", "rate_limit", 429),
        ("groq", "openai/gpt-oss-20b", "google", "gemini-2.0-flash", "auth_error", 401),
        ("google", "gemini-2.0-flash", "groq", "openai/gpt-oss-20b", "rate_limit", 429),
        ("google", "gemini-2.0-flash", "groq", "openai/gpt-oss-20b", "auth_error", 401),
    ],
)
def test_stage3a_and_verification_share_fallback_and_report_actual_provider(
    primary, p_model, fallback, f_model, err_class, status_code
):
    stack = _make_stack(primary, p_model, fallback, f_model)

    def _adapter_factory(cfg):
        if cfg.provider == primary:
            return _StubAdapter(
                lambda n, s, u: ProviderCallError(
                    f"{primary} {err_class}",
                    provider=primary,
                    model=cfg.model,
                    error_class=err_class,
                    status_code=status_code,
                    retryable=False,
                )
            )
        def _ok(n, s, u):
            if "identify" in s.lower():
                return {"items": [{"sentence_id": "S1", "status": "factual_candidate", "claim_type": "externally_verifiable", "reason": "ok"}]}
            if "decompose" in s.lower():
                return {"items": [{"sentence_id": "S1", "atomic_claims": ["Model X achieved 98% accuracy."]}]}
            return {
                "verdict": "CONTRADICTED",
                "confidence": 0.9,
                "evidence_quote": "Model X achieved 92% accuracy.",
                "mismatch_categories": ["NUMERICAL_MISMATCH"],
                "explanation": "98% vs 92%",
                "correction_suggestion": "Model X achieved 92% accuracy.",
            }
        return _StubAdapter(_ok)

    mgr = ProviderManager(stack, adapter_factory=_adapter_factory, sleep_fn=lambda _: None)
    s2 = _stage2()

    # Stage 3A via shared ProviderManager
    s3a = process_claims(s2, mgr, batch_size=5)
    assert s3a["configured_provider"] == primary
    assert s3a["configured_model"] == p_model
    assert s3a["provider"] == fallback
    assert s3a["model"] == f_model
    assert s3a["llm_actually_used"] is True
    assert s3a["atomic_claim_count"] == 1
    assert s3a["fallback_events"]

    # Verification via the SAME ProviderManager
    s2["claim_processing"] = s3a
    ver = run_verification_pipeline(
        s2,
        llm=mgr,
        provided_evidence_map={"1": {"title": "Model X", "pages": [{"page_number": 1, "text": "Model X achieved 92% accuracy."}]}},
        enable_dual_verification=False,
    )
    assert ver["configured_llm_provider"] == primary
    assert ver["llm_actually_used"] is True
    assert ver["llm_provider"] == fallback
    assert ver["llm_model"] == f_model


def test_offline_mode_makes_zero_api_calls_and_no_paid_openai_fallback(monkeypatch):
    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "none")
    monkeypatch.setenv("CITEGUARD_FALLBACK_PROVIDERS", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-use-automatically-123456")

    stack = ProviderStackConfig.from_environment()
    assert stack.primary.provider == "none"
    assert stack.fallbacks == ()
    assert stack.allow_paid_fallback is False

    ver = run_verification_pipeline(
        _stage2(),
        llm=None,
        provided_evidence_map={"1": {"title": "Model X", "pages": [{"page_number": 1, "text": "Model X achieved 92% accuracy."}]}},
        enable_dual_verification=False,
    )
    assert ver["llm_actually_used"] is False
    assert ver["llm_provider"] is None
    assert ver["configured_llm_provider"] is None
