"""Centralized multi-provider manager with strict free-tier automatic fallback."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

from modules.claim_identification.llm_service import (
    LLMUnavailableError,
    RateLimitError,
)
from modules.llm_provider.model_config import ProviderConfig, ProviderStackConfig
from modules.llm_provider.providers.google import GoogleAIStudioAdapter
from modules.llm_provider.providers.groq import GroqAdapter
from modules.llm_provider.providers.openai_compat import (
    OpenAICompatAdapter,
    ProviderCallError,
)
from modules.llm_provider.providers.openrouter import OpenRouterAdapter
from modules.llm_provider.quota_manager import QuotaManager
from modules.llm_provider.response_parser import redact_secrets


class AllProvidersExhaustedError(RateLimitError):
    """Raised when every configured free provider failed or is in cooldown."""

    def __init__(self, message: str, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = attempts


def build_adapter(config: ProviderConfig) -> Any:
    """Create the appropriate adapter for a normalized ProviderConfig."""
    p = config.provider.strip().lower()
    if p == "openrouter" or "openrouter.ai" in config.base_url.lower():
        return OpenRouterAdapter(config)
    if p == "groq" or "groq.com" in config.base_url.lower():
        return GroqAdapter(config)
    if p == "google":
        return GoogleAIStudioAdapter(config)
    return OpenAICompatAdapter(config)


class ProviderManager:
    """Routes all AI calls through configured free providers with fallback & caching.

    Implements the existing `LLMClient` protocol (`.provider`, `.model`,
    `.generate_json(system_prompt, user_prompt)`) so existing Stage 3A code
    works directly with automatic fallback.
    """

    def __init__(
        self,
        stack_config: ProviderStackConfig,
        *,
        quota_manager: QuotaManager | None = None,
        cache_dir: Path | None = None,
        adapter_factory: Callable[[ProviderConfig], Any] = build_adapter,
        max_retries_per_provider: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        prompt_version: str = "v1",
    ) -> None:
        self.stack_config = stack_config
        self.config = stack_config.primary
        self.provider = stack_config.primary.provider
        self.model = stack_config.primary.model
        self.quota_manager = quota_manager or QuotaManager()
        self.cache_dir = cache_dir
        self._adapter_factory = adapter_factory
        self.max_retries_per_provider = max(1, max_retries_per_provider)
        self._sleep = sleep_fn
        self.prompt_version = prompt_version

        self._memory_cache: dict[str, dict[str, Any]] = {}
        self.cache_hits = 0
        self.recovered_temporary_errors = 0
        self.last_used_provider = self.provider
        self.last_used_model = self.model
        self.current_source_sha256: str | None = None
        self.fallback_events: list[dict[str, Any]] = []

    def _cache_key(self, system_prompt: str, user_prompt: str, role: str = "primary") -> str:
        payload = {
            "prompt_version": self.prompt_version,
            "role": role,
            "system": system_prompt,
            "user": user_prompt,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        if key in self._memory_cache:
            return json.loads(json.dumps(self._memory_cache[key]))
        if self.cache_dir:
            path = self.cache_dir / f"llm_{key}.json"
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("response"), dict):
                        self._memory_cache[key] = data["response"]
                        return json.loads(json.dumps(data["response"]))
                except (OSError, json.JSONDecodeError):
                    return None
        return None

    def _write_cache(self, key: str, response: dict[str, Any], provider: str, model: str) -> None:
        self._memory_cache[key] = json.loads(json.dumps(response))
        if self.cache_dir:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path = self.cache_dir / f"llm_{key}.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "cache_key": key,
                            "prompt_version": self.prompt_version,
                            "provider": provider,
                            "model": model,
                            "source_sha256": self.current_source_sha256,
                            "response": response,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                tmp.replace(path)
            except OSError:
                pass

    def _ordered_candidates(self, prefer_secondary: bool = False) -> list[ProviderConfig]:
        candidates = self.stack_config.all_providers()
        if prefer_secondary and len(candidates) > 1:
            return candidates[1:] + candidates[:1]
        return candidates

    def generate_json_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        use_cache: bool = True,
        prefer_secondary: bool = False,
        cache_role: str = "primary",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Call configured free providers in order and return (json_dict, metadata)."""
        candidates = [c for c in self._ordered_candidates(prefer_secondary) if c.provider != "none"]
        if not candidates:
            raise LLMUnavailableError(
                "No LLM provider is configured. Set CITEGUARD_LLM_PROVIDER and API key(s) in .env."
            )

        key = self._cache_key(system_prompt, user_prompt, role=cache_role)
        if use_cache:
            cached = self._read_cache(key)
            if cached is not None:
                self.cache_hits += 1
                return cached, {
                    "provider": self.last_used_provider,
                    "model": self.last_used_model,
                    "cache_hit": True,
                    "fallback_used": False,
                    "attempts": [],
                }

        attempts: list[dict[str, Any]] = []
        primary_name = self.stack_config.primary.provider
        primary_model = self.stack_config.primary.model

        for cfg in candidates:
            if not cfg.api_key:
                attempts.append({
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "status": "skipped_no_key",
                    "error": "No API key configured.",
                })
                continue
            if not self.quota_manager.is_available(cfg.provider, cfg.model):
                attempts.append({
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "status": "skipped_cooldown",
                    "error": "Provider is in temporary quota/rate-limit cooldown.",
                })
                continue

            adapter = self._adapter_factory(cfg)
            recovered = False
            for retry_idx in range(self.max_retries_per_provider):
                self.quota_manager.record_attempt(cfg.provider, cfg.model)
                try:
                    parsed = adapter.generate_json(system_prompt, user_prompt)
                    if not isinstance(parsed, dict):
                        raise ProviderCallError(
                            f"{cfg.provider} returned non-object JSON.",
                            provider=cfg.provider,
                            model=cfg.model,
                            error_class="malformed_response",
                            retryable=False,
                        )
                    self.quota_manager.record_success(cfg.provider, cfg.model)
                    if recovered:
                        self.recovered_temporary_errors += 1
                    fallback_used = (cfg.provider, cfg.model) != (primary_name, primary_model)
                    if fallback_used:
                        self.fallback_events.append({
                            "from_provider": primary_name,
                            "from_model": primary_model,
                            "to_provider": cfg.provider,
                            "to_model": cfg.model,
                            "resumed": True,
                            "prior_attempts": list(attempts),
                        })
                    self.last_used_provider = cfg.provider
                    self.last_used_model = cfg.model
                    if use_cache:
                        self._write_cache(key, parsed, cfg.provider, cfg.model)
                    return parsed, {
                        "provider": cfg.provider,
                        "model": cfg.model,
                        "cache_hit": False,
                        "fallback_used": fallback_used,
                        "attempts": attempts,
                    }
                except ProviderCallError as error:
                    safe_msg = redact_secrets(str(error), [cfg.api_key])
                    attempts.append({
                        "provider": cfg.provider,
                        "model": cfg.model,
                        "attempt": retry_idx + 1,
                        "status": error.error_class,
                        "status_code": error.status_code,
                        "error": safe_msg,
                    })
                    if error.daily_quota:
                        self.quota_manager.record_failure(
                            cfg.provider,
                            cfg.model,
                            error_class=error.error_class,
                            reason=safe_msg,
                            cooldown_seconds=3600.0,
                            daily_quota=True,
                            rate_limit=True,
                        )
                        break  # Do not retry exhausted daily quota.
                    if error.retryable and retry_idx + 1 < self.max_retries_per_provider:
                        delay = error.retry_after if error.retry_after > 0 else (2 ** retry_idx)
                        delay = min(max(0.0, delay), 30.0)
                        recovered = True
                        if delay > 0:
                            self._sleep(delay)
                        continue
                    cooldown = 60.0 if error.error_class in ("rate_limit", "server_error") else 0.0
                    self.quota_manager.record_failure(
                        cfg.provider,
                        cfg.model,
                        error_class=error.error_class,
                        reason=safe_msg,
                        cooldown_seconds=cooldown,
                        daily_quota=False,
                        rate_limit=(error.error_class == "rate_limit"),
                    )
                    break

        summary_parts = [
            f"{a['provider']}/{a['model']}: {a['status']}" for a in attempts
        ]
        raise AllProvidersExhaustedError(
            "All configured free LLM providers are unavailable or exhausted ("
            + "; ".join(summary_parts)
            + "). Processing paused safely without switching to paid models.",
            attempts=attempts,
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """LLMClient-compatible interface returning only the JSON dict."""
        data, _meta = self.generate_json_with_meta(system_prompt, user_prompt)
        return data

    def has_configured_provider(self) -> bool:
        return any(
            c.provider != "none" and bool(c.api_key)
            for c in self.stack_config.all_providers()
        )

    def has_independent_secondary(self) -> bool:
        configured = [
            (c.provider, c.model)
            for c in self.stack_config.all_providers()
            if c.provider != "none" and bool(c.api_key)
        ]
        return len(set(configured)) >= 2

    def health_check(self) -> dict[str, Any]:
        """Test each configured provider with a tiny JSON prompt."""
        results = []
        for cfg in self.stack_config.all_providers():
            entry: dict[str, Any] = cfg.masked_summary()
            if cfg.provider == "none":
                entry["status"] = "disabled"
                entry["message"] = "Provider disabled."
                results.append(entry)
                continue
            if not cfg.api_key:
                entry["status"] = "missing_key"
                entry["message"] = "No API key configured in environment."
                results.append(entry)
                continue
            if not self.quota_manager.is_available(cfg.provider, cfg.model):
                entry["status"] = "cooldown"
                entry["message"] = "Temporarily in cooldown after quota/rate-limit error."
                results.append(entry)
                continue
            try:
                adapter = self._adapter_factory(cfg)
                resp = adapter.generate_json(
                    "Return JSON only.",
                    'Return {"ok": true}',
                )
                ok = isinstance(resp, dict) and bool(resp.get("ok", True))
                entry["status"] = "healthy" if ok else "unexpected_response"
                entry["message"] = "Responded with valid JSON." if ok else str(resp)[:120]
            except ProviderCallError as error:
                entry["status"] = error.error_class
                entry["message"] = redact_secrets(str(error), [cfg.api_key])[:200]
            results.append(entry)
        return {
            "primary": self.stack_config.primary.masked_summary(),
            "fallbacks": [f.masked_summary() for f in self.stack_config.fallbacks],
            "allow_paid_fallback": False,
            "providers": results,
            "quota_state": self.quota_manager.summary(),
        }
