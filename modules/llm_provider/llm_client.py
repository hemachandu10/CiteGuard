"""Convenience factories for CiteGuard's centralized ProviderManager."""

from __future__ import annotations

from pathlib import Path

from config.settings import CACHE_DIR
from modules.llm_provider.model_config import ProviderConfig, ProviderStackConfig
from modules.llm_provider.provider_manager import ProviderManager
from modules.llm_provider.quota_manager import QuotaManager


def create_provider_manager(
    *,
    primary_override: ProviderConfig | None = None,
    cache_dir: Path | None = CACHE_DIR,
    quota_state_path: Path | None = None,
    prompt_version: str = "v1",
) -> ProviderManager:
    """Create a ProviderManager from environment config with optional primary override."""
    env_stack = ProviderStackConfig.from_environment()
    if primary_override is not None:
        filtered_fallbacks = tuple(
            fb
            for fb in env_stack.fallbacks
            if (fb.provider, fb.model) != (primary_override.provider, primary_override.model)
        )
        stack = ProviderStackConfig(
            primary=primary_override,
            fallbacks=filtered_fallbacks,
            batch_size=env_stack.batch_size,
            allow_paid_fallback=False,
        )
    else:
        stack = env_stack

    qpath = quota_state_path or (cache_dir / "provider_quota.json" if cache_dir else None)
    return ProviderManager(
        stack,
        quota_manager=QuotaManager(state_path=qpath),
        cache_dir=cache_dir,
        prompt_version=prompt_version,
    )


def get_default_llm_client() -> ProviderManager:
    """Return the default environment-configured ProviderManager."""
    return create_provider_manager()
