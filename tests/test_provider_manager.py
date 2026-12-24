"""Tests for multi-provider free-tier LLM fallback, quota tracking, and safety guards."""

from __future__ import annotations

import pytest

from modules.llm_provider.model_config import (
    ProviderConfig,
    ProviderStackConfig,
    is_explicitly_free_model,
)
from modules.llm_provider.provider_manager import (
    AllProvidersExhaustedError,
    ProviderManager,
)
from modules.llm_provider.providers.openai_compat import ProviderCallError
from modules.llm_provider.quota_manager import QuotaManager
from modules.llm_provider.response_parser import (
    is_daily_quota_message,
    parse_json_object,
    parse_retry_after,
    redact_secrets,
)


class _FakeAdapter:
    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = 0

    def generate_json(self, system_prompt, user_prompt):
        self.calls += 1
        outcome = self.behavior(self.calls, system_prompt, user_prompt)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _cfg(provider: str, model: str, key: str = "test-key", *, is_fallback: bool = False, free: bool = True) -> ProviderConfig:
    return ProviderConfig(
        provider=provider,
        model=model,
        api_key=key,
        base_url="https://example.invalid/v1",
        is_fallback=is_fallback,
        is_free_tier_safe=free,
    )


def test_no_paid_fallback_blocks_non_free_openrouter_and_openai(monkeypatch):
    assert is_explicitly_free_model("openrouter", "meta-llama/llama-3.3-70b-instruct:free") is True
    assert is_explicitly_free_model("openrouter", "openai/gpt-4o") is False
    assert is_explicitly_free_model("openai", "gpt-4o-mini") is False

    monkeypatch.setenv("CITEGUARD_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key_123456")
    monkeypatch.setenv("CITEGUARD_FALLBACK_PROVIDERS", "openai,openrouter,google")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-be-auto-used")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake-key-123456")
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet")  # NOT :free
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaFakeKeyValue1234567890")

    stack = ProviderStackConfig.from_environment()
    providers = [c.provider for c in stack.all_providers()]
    assert providers == ["groq", "google"]


def test_automatic_fallback_on_daily_quota_without_retrying_exhausted_provider(tmp_path):
    primary = _cfg("groq", "openai/gpt-oss-20b")
    fallback = _cfg("google", "gemini-2.0-flash", is_fallback=True)
    stack = ProviderStackConfig(primary=primary, fallbacks=(fallback,))
    adapters = {}

    def factory(cfg):
        if cfg.provider not in adapters:
            if cfg.provider == "groq":
                adapters[cfg.provider] = _FakeAdapter(
                    lambda n, s, u: ProviderCallError(
                        "groq HTTP 429 daily quota exhausted",
                        provider="groq",
                        model=cfg.model,
                        error_class="daily_quota_exhausted",
                        status_code=429,
                        daily_quota=True,
                        retryable=False,
                    )
                )
            else:
                adapters[cfg.provider] = _FakeAdapter(lambda n, s, u: {"ok": True, "source": "google"})
        return adapters[cfg.provider]

    qm = QuotaManager(state_path=tmp_path / "quota.json")
    mgr = ProviderManager(stack, quota_manager=qm, adapter_factory=factory, sleep_fn=lambda _: None)
    data, meta = mgr.generate_json_with_meta("sys", "user", use_cache=False)

    assert data == {"ok": True, "source": "google"}
    assert meta["fallback_used"] is True
    assert meta["provider"] == "google"
    assert adapters["groq"].calls == 1  # Daily quota is not retried
    assert qm.is_available("groq", "openai/gpt-oss-20b") is False
    assert len(mgr.fallback_events) == 1


def test_retryable_rate_limit_retries_before_succeeding():
    primary = _cfg("openrouter", "model:free")
    stack = ProviderStackConfig(primary=primary)
    adapter = _FakeAdapter(
        lambda n, s, u: (
            ProviderCallError(
                "429 temporary",
                provider="openrouter",
                model="model:free",
                error_class="rate_limit",
                status_code=429,
                retryable=True,
                retry_after=0.0,
            )
            if n == 1
            else {"recovered": True}
        )
    )
    mgr = ProviderManager(
        stack,
        adapter_factory=lambda _: adapter,
        max_retries_per_provider=2,
        sleep_fn=lambda _: None,
    )
    result = mgr.generate_json("sys", "user")
    assert result == {"recovered": True}
    assert adapter.calls == 2
    assert mgr.recovered_temporary_errors == 1


def test_all_providers_exhausted_raises_safely_with_attempt_history():
    p1 = _cfg("groq", "m1")
    p2 = _cfg("google", "m2", is_fallback=True)
    stack = ProviderStackConfig(primary=p1, fallbacks=(p2,))

    def factory(cfg):
        return _FakeAdapter(
            lambda n, s, u: ProviderCallError(
                f"{cfg.provider} down",
                provider=cfg.provider,
                model=cfg.model,
                error_class="server_error",
                status_code=503,
                retryable=False,
            )
        )

    mgr = ProviderManager(stack, adapter_factory=factory, sleep_fn=lambda _: None)
    with pytest.raises(AllProvidersExhaustedError) as exc_info:
        mgr.generate_json("sys", "user")
    assert len(exc_info.value.attempts) == 2
    assert "without switching to paid models" in str(exc_info.value)


def test_persistent_cache_reuses_result_without_repeat_api_call(tmp_path):
    primary = _cfg("groq", "m1")
    stack = ProviderStackConfig(primary=primary)
    adapter = _FakeAdapter(lambda n, s, u: {"answer": 42})

    mgr1 = ProviderManager(stack, cache_dir=tmp_path, adapter_factory=lambda _: adapter)
    r1, m1 = mgr1.generate_json_with_meta("sys", "user")
    mgr2 = ProviderManager(stack, cache_dir=tmp_path, adapter_factory=lambda _: adapter)
    r2, m2 = mgr2.generate_json_with_meta("sys", "user")

    assert r1 == r2 == {"answer": 42}
    assert m1["cache_hit"] is False
    assert m2["cache_hit"] is True
    assert adapter.calls == 1


def test_response_parser_and_secret_redaction():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! Here is JSON: {"b": 2} thanks') == {"b": 2}
    assert is_daily_quota_message("Free-models-per-day quota exceeded") is True
    assert is_daily_quota_message("retry in 2 seconds") is False
    assert parse_retry_after({"Retry-After": "12"}) == 12.0
    assert parse_retry_after({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}) == 0.0
    redacted = redact_secrets("Bearer supersecret123456 and sk-abcdefghijklmnop", ["mycustomkey"])
    assert "supersecret123456" not in redacted
    assert "sk-abcdefghijklmnop" not in redacted


def test_health_check_masks_keys_and_reports_status():
    p1 = _cfg("groq", "m1", key="gsk_super_secret_key_value")
    p2 = _cfg("google", "m2", key="", is_fallback=True)
    stack = ProviderStackConfig(primary=p1, fallbacks=(p2,))
    mgr = ProviderManager(
        stack,
        adapter_factory=lambda cfg: _FakeAdapter(lambda n, s, u: {"ok": True}),
    )
    report = mgr.health_check()
    assert report["allow_paid_fallback"] is False
    assert "gsk_super_secret_key_value" not in str(report)
    statuses = {row["provider"]: row["status"] for row in report["providers"]}
    assert statuses == {"groq": "healthy", "google": "missing_key"}


def test_prefer_secondary_routes_to_fallback_first():
    p1 = _cfg("groq", "m1")
    p2 = _cfg("google", "m2", is_fallback=True)
    stack = ProviderStackConfig(primary=p1, fallbacks=(p2,))
    mgr = ProviderManager(
        stack,
        adapter_factory=lambda cfg: _FakeAdapter(lambda n, s, u: {"who": cfg.provider}),
    )
    data, meta = mgr.generate_json_with_meta("sys", "user", prefer_secondary=True, use_cache=False)
    assert data == {"who": "google"}
    assert meta["provider"] == "google"


@pytest.mark.parametrize(
    ("error_class", "status_code", "retryable", "expected_primary_calls"),
    [
        ("timeout", None, True, 2),
        ("server_error", 503, True, 2),
        ("auth_error", 401, False, 1),
        ("malformed_response", None, False, 1),
    ],
)
def test_fallback_handles_timeout_5xx_auth_and_malformed_errors(
    error_class, status_code, retryable, expected_primary_calls
):
    primary = _cfg("groq", "m1")
    fallback = _cfg("openrouter", "model:free", is_fallback=True)
    stack = ProviderStackConfig(primary=primary, fallbacks=(fallback,))
    adapters = {}

    def factory(cfg):
        if cfg.provider not in adapters:
            if cfg.provider == "groq":
                adapters[cfg.provider] = _FakeAdapter(
                    lambda n, s, u: ProviderCallError(
                        f"groq {error_class}",
                        provider="groq",
                        model=cfg.model,
                        error_class=error_class,
                        status_code=status_code,
                        retryable=retryable,
                    )
                )
            else:
                adapters[cfg.provider] = _FakeAdapter(
                    lambda n, s, u: {"ok": True, "recovered_by": "openrouter"}
                )
        return adapters[cfg.provider]

    mgr = ProviderManager(
        stack,
        adapter_factory=factory,
        max_retries_per_provider=2,
        sleep_fn=lambda _: None,
    )
    data, meta = mgr.generate_json_with_meta("sys", "user", use_cache=False)
    assert data == {"ok": True, "recovered_by": "openrouter"}
    assert meta["fallback_used"] is True
    assert meta["provider"] == "openrouter"
    assert adapters["groq"].calls == expected_primary_calls
