"""Opt-in live integration tests for scholarly APIs and configured free LLM providers.

Disabled by default so `pytest` stays 100% offline and deterministic.
Enable explicitly with:
  $env:CITEGUARD_LIVE_SCHOLARLY_TEST="1"
  $env:CITEGUARD_LIVE_LLM_TEST="1"
Never makes paid calls or prints secrets.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from modules.evidence_retrieval.scholarly_sources import (
    search_arxiv,
    search_europe_pmc,
    search_openalex,
    search_pubmed,
    search_semantic_scholar,
)
from modules.llm_provider.llm_client import create_provider_manager


@pytest.mark.skipif(
    os.getenv("CITEGUARD_LIVE_SCHOLARLY_TEST") != "1",
    reason="Set CITEGUARD_LIVE_SCHOLARLY_TEST=1 to run live free scholarly API checks.",
)
@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("openalex", search_openalex),
        ("arxiv", search_arxiv),
        ("semantic_scholar", search_semantic_scholar),
        ("pubmed", search_pubmed),
        ("europe_pmc", search_europe_pmc),
    ],
)
def test_live_scholarly_api_adapter(name, fn):
    hits = fn("attention is all you need", max_results=1)
    assert isinstance(hits, list)
    if hits:
        assert hits[0]["source"] == name
        assert hits[0]["title"]


@pytest.mark.skipif(
    os.getenv("CITEGUARD_LIVE_LLM_TEST") != "1",
    reason="Set CITEGUARD_LIVE_LLM_TEST=1 to run live free-tier LLM provider check.",
)
def test_live_configured_free_llm_provider():
    mgr = create_provider_manager()
    assert mgr.has_configured_provider(), "No free-tier provider configured in .env."
    assert mgr.stack_config.allow_paid_fallback is False
    report = mgr.health_check()
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] provider health: {report['primary']['provider']}/{report['primary']['model']}")
    assert any(p["status"] == "healthy" for p in report["providers"])
