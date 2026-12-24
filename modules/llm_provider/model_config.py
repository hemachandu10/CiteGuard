"""Provider configuration, environment loading, and free-tier safety guards."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# Default base URLs and free-tier-oriented default models.
# Users should verify current model availability/quotas in their own accounts.
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "key_env": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
    },
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.0-flash",
        "key_env": "GOOGLE_API_KEY",
        "model_env": "GOOGLE_MODEL",
    },
    "openai-compatible": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "key_env": "CITEGUARD_LLM_API_KEY",
        "model_env": "CITEGUARD_LLM_MODEL",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
        "model_env": "CITEGUARD_LLM_MODEL",
    },
}

# Known free-tier providers supported by CiteGuard's automatic fallback.
FREE_TIER_PROVIDERS = {"openrouter", "groq", "google", "openai-compatible"}


def is_explicitly_free_model(provider: str, model: str, allow_unmarked_custom: bool = False) -> bool:
    """Return True if a (provider, model) pair is safe under the no-paid-fallback policy.

    - OpenRouter: strictly require the ':free' model suffix unless explicitly allowed.
    - Groq / Google AI Studio: allowed only when the user explicitly configured them
      with their own key (their free tiers are account-scoped).
    - openai / generic openai-compatible: NOT auto-included as a paid fallback unless
      explicitly configured by the user as primary or with CITEGUARD_ALLOW_NON_FREE_FALLBACK=1.
    """
    p = provider.strip().lower()
    m = model.strip().lower()
    if p == "none" or not m:
        return False
    if p == "openrouter":
        return m.endswith(":free") or allow_unmarked_custom
    if p in ("groq", "google"):
        return True
    if p == "openai-compatible":
        return allow_unmarked_custom or os.getenv("CITEGUARD_ALLOW_NON_FREE_FALLBACK", "0") == "1"
    return False


def _first_env(*names: str) -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return ""


def _safe_int(value: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ProviderConfig:
    """Normalized configuration for a single inference provider."""

    provider: str
    model: str
    api_key: str | None = None
    base_url: str = ""
    timeout_seconds: int = 60
    max_tokens: int = 4096
    temperature: float = 0.0
    is_fallback: bool = False
    is_free_tier_safe: bool = True

    def masked_summary(self) -> dict[str, object]:
        """Return a safe-to-log summary containing NO credentials."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_seconds": self.timeout_seconds,
            "has_api_key": bool(self.api_key),
            "is_fallback": self.is_fallback,
            "is_free_tier_safe": self.is_free_tier_safe,
        }


@dataclass(frozen=True)
class ProviderStackConfig:
    """Primary + explicitly configured free-tier fallback providers."""

    primary: ProviderConfig
    fallbacks: tuple[ProviderConfig, ...] = field(default_factory=tuple)
    batch_size: int = 10
    allow_paid_fallback: bool = False  # Always False by default; enforced strictly.

    def all_providers(self) -> list[ProviderConfig]:
        items = [self.primary]
        for fb in self.fallbacks:
            if not self.allow_paid_fallback and not fb.is_free_tier_safe:
                continue
            items.append(fb)
        return items

    @classmethod
    def from_environment(cls) -> "ProviderStackConfig":
        raw_primary = _first_env("CITEGUARD_LLM_PROVIDER") or "none"
        primary_name = raw_primary.strip().lower()
        if primary_name in ("", "none", "disabled"):
            primary_name = "none"

        timeout = _safe_int(os.getenv("CITEGUARD_LLM_TIMEOUT_SECONDS", "60"), 60, minimum=5)
        batch_size = _safe_int(os.getenv("CITEGUARD_LLM_BATCH_SIZE", "10"), 10, minimum=1)

        if primary_name == "none":
            primary = ProviderConfig(
                provider="none",
                model="none",
                api_key=None,
                base_url="",
                timeout_seconds=timeout,
                is_fallback=False,
                is_free_tier_safe=False,
            )
        else:
            primary = _build_provider_config(
                primary_name,
                timeout=timeout,
                is_fallback=False,
            )

        raw_fallbacks = os.getenv("CITEGUARD_FALLBACK_PROVIDERS", "")
        fallback_list: list[ProviderConfig] = []
        seen = {(primary.provider, primary.model)}
        for token in raw_fallbacks.split(","):
            name = token.strip().lower()
            if not name or name in ("none", "disabled"):
                continue
            # Never auto-fallback to OpenAI paid API.
            if name == "openai":
                continue
            fb = _build_provider_config(name, timeout=timeout, is_fallback=True)
            if (fb.provider, fb.model) in seen:
                continue
            if not fb.api_key:
                # Skip unconfigured fallbacks quietly; user hasn't provided credentials.
                continue
            if not fb.is_free_tier_safe:
                continue
            seen.add((fb.provider, fb.model))
            fallback_list.append(fb)

        return cls(
            primary=primary,
            fallbacks=tuple(fallback_list),
            batch_size=batch_size,
            allow_paid_fallback=False,
        )


def _build_provider_config(
    provider_name: str,
    *,
    timeout: int = 60,
    is_fallback: bool = False,
) -> ProviderConfig:
    defaults = PROVIDER_DEFAULTS.get(provider_name, PROVIDER_DEFAULTS["openai-compatible"])

    if is_fallback:
        model = _first_env(defaults["model_env"]) or defaults["model"]
        base_url = (
            _first_env(f"{provider_name.upper().replace('-', '_')}_BASE_URL")
            or defaults["base_url"]
        ).rstrip("/")
        if provider_name == "google":
            api_key = _first_env("GOOGLE_API_KEY", "GEMINI_API_KEY") or None
        else:
            api_key = _first_env(defaults["key_env"]) or None
    else:
        model = _first_env("CITEGUARD_LLM_MODEL", defaults["model_env"]) or defaults["model"]
        base_url = (
            _first_env("CITEGUARD_LLM_BASE_URL") or defaults["base_url"]
        ).rstrip("/")
        if provider_name == "google":
            api_key = _first_env("CITEGUARD_LLM_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY") or None
        elif provider_name == "groq":
            api_key = _first_env("CITEGUARD_LLM_API_KEY", "GROQ_API_KEY") or None
        elif provider_name == "openrouter":
            api_key = _first_env("CITEGUARD_LLM_API_KEY", "OPENROUTER_API_KEY") or None
        elif provider_name == "openai":
            api_key = _first_env("CITEGUARD_LLM_API_KEY", "OPENAI_API_KEY") or None
        else:
            api_key = _first_env("CITEGUARD_LLM_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY") or None

    # Auto-detect openrouter/groq when user passes openai-compatible with their base_url.
    effective_name = provider_name
    if provider_name == "openai-compatible":
        if "openrouter.ai" in base_url.lower():
            effective_name = "openrouter"
        elif "groq.com" in base_url.lower():
            effective_name = "groq"

    free_safe = is_explicitly_free_model(
        effective_name,
        model,
        allow_unmarked_custom=(not is_fallback and provider_name == "openai-compatible"),
    )

    return ProviderConfig(
        provider=effective_name,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout,
        is_fallback=is_fallback,
        is_free_tier_safe=free_safe,
    )
