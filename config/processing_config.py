"""Centralized Automatic / Manual processing configuration resolver for CiteGuard.

Single source of truth connecting Streamlit Advanced Settings to the actual
backend pipeline and report exporters. Never stores API keys or local secrets.
"""

from __future__ import annotations

from typing import Any


MIN_BATCH_SIZE = 1
MAX_BATCH_SIZE = 30
DEFAULT_BATCH_SIZE = 10
PILOT_SENTENCE_LIMIT = 20


def clamp_batch_size(value: Any, *, default: int = DEFAULT_BATCH_SIZE) -> int:
    """Validate and clamp manual batch size into [MIN_BATCH_SIZE, MAX_BATCH_SIZE]."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    if n < MIN_BATCH_SIZE:
        raise ValueError(f"Batch size must be at least {MIN_BATCH_SIZE} (got {n}).")
    if n > MAX_BATCH_SIZE:
        raise ValueError(f"Batch size must not exceed {MAX_BATCH_SIZE} (got {n}).")
    return n


def resolve_processing_config(
    *,
    config_mode: str = "automatic",
    llm_mode: str = "auto",
    provider: str = "none",
    model: str = "",
    has_api_key: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pilot_mode: bool = False,
    run_verification: bool = True,
    allow_online_search: bool = False,
    allow_direct_url: bool = False,
    enable_dual_verification: bool = True,
    nli_backend: str = "lexical_heuristic_nli",
    retrieval_backend: str = "bm25_tfidf",
) -> dict[str, Any]:
    """Return both `requested` and `effective` sanitized configuration metadata."""
    mode = "manual" if str(config_mode).strip().lower() == "manual" else "automatic"
    req_llm_mode = llm_mode if llm_mode in ("auto", "enabled", "offline") else "auto"
    warnings: list[str] = []

    requested: dict[str, Any] = {
        "config_mode": mode,
        "llm_mode": req_llm_mode if mode == "manual" else "auto",
        "llm_provider": provider,
        "llm_model": model if provider != "none" else None,
        "batch_size": batch_size if mode == "manual" else DEFAULT_BATCH_SIZE,
        "pilot_mode": bool(pilot_mode) if mode == "manual" else False,
        "run_verification": bool(run_verification),
        "allow_online_search": bool(allow_online_search),
        "allow_direct_url": bool(allow_direct_url),
        "enable_dual_verification": bool(enable_dual_verification),
        "retrieval_backend": retrieval_backend,
        "nli_backend": nli_backend,
    }

    # Effective batch size (strictly validated in manual mode)
    eff_batch = DEFAULT_BATCH_SIZE
    if mode == "manual":
        try:
            eff_batch = clamp_batch_size(batch_size)
        except ValueError as err:
            warnings.append(str(err))
            eff_batch = max(MIN_BATCH_SIZE, min(MAX_BATCH_SIZE, DEFAULT_BATCH_SIZE))

    # Effective LLM activation — never treat missing key as usable!
    provider_clean = (provider or "none").strip().lower()
    if mode == "automatic":
        eff_llm_enabled = bool(provider_clean != "none" and has_api_key and run_verification)
        eff_llm_label = (
            "Automatic AI-assisted"
            if (provider_clean != "none" and has_api_key)
            else "Offline deterministic"
        )
        eff_pilot = False
    else:
        if req_llm_mode == "offline" or provider_clean == "none":
            eff_llm_enabled = False
            eff_llm_label = "Offline deterministic"
        elif req_llm_mode == "enabled" and not has_api_key:
            eff_llm_enabled = False
            eff_llm_label = "Offline deterministic"
            warnings.append(
                f"LLM processing was requested for '{provider_clean}', but no API key is configured. "
                "Running offline deterministic mode instead."
            )
        else:
            eff_llm_enabled = bool(provider_clean != "none" and has_api_key)
            eff_llm_label = "Manual AI-assisted" if eff_llm_enabled else "Offline deterministic"
        eff_pilot = bool(pilot_mode)

    effective: dict[str, Any] = {
        "config_mode": mode,
        "analysis_mode_label": eff_llm_label,
        "llm_claim_processing_enabled": eff_llm_enabled,
        "llm_provider": provider_clean if eff_llm_enabled else "none",
        "llm_model": model if eff_llm_enabled else None,
        "batch_size": eff_batch,
        "pilot_mode": eff_pilot,
        "pilot_sentence_limit": PILOT_SENTENCE_LIMIT if eff_pilot else None,
        "run_verification": bool(run_verification),
        "allow_online_search": bool(allow_online_search),
        "allow_direct_url": bool(allow_direct_url),
        "enable_dual_verification": bool(enable_dual_verification),
        "retrieval_backend": retrieval_backend,
        "nli_backend": nli_backend,
    }

    return {
        "config_mode": mode,
        "requested": requested,
        "effective": effective,
        "warnings": warnings,
    }
