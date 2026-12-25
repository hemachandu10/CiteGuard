"""Tests verifying cache growth stays strictly bounded across repeated uploads."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from modules.evidence_retrieval.scholarly_sources import search_multi_source
from modules.pdf_processing.retention import (
    get_cache_storage_breakdown,
    get_storage_summary,
    prune_shared_cache,
    register_paper_and_prune,
)


def _dirs(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for k in ("uploads", "processed", "checkpoints", "cache"):
        d = tmp_path / k
        d.mkdir(parents=True, exist_ok=True)
        out[k] = d
    return out


def _make_paper(d: dict[str, Path], name: str, sha: str) -> tuple[Path, Path, Path]:
    pdf = d["uploads"] / f"{name}.pdf"
    jsn = d["processed"] / f"{name}.json"
    llm = d["cache"] / f"llm_{name}.json"
    pdf.write_bytes(b"%PDF-1.4-" + name.encode("utf-8"))
    jsn.write_text(json.dumps({"document": {"original_filename": f"{name}.pdf"}, "source_sha256": sha}), encoding="utf-8")
    llm.write_text(json.dumps({"source_sha256": sha, "response": {"ok": True}}), encoding="utf-8")
    return pdf, jsn, llm


def test_scholarly_cache_deduplicates_normalized_queries_and_respects_ttl(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    calls = 0

    def _fake_adapter(query: str, max_results: int = 2) -> list[dict]:
        nonlocal calls
        calls += 1
        return [{"source": "openalex", "title": "Paper X", "doi": "10.1/x"}]

    adapters = {"openalex": _fake_adapter}
    r1 = search_multi_source("  Quantum   Computing ", sources=("openalex",), cache_dir=cache_dir, adapters=adapters)
    r2 = search_multi_source("quantum computing", sources=("openalex",), cache_dir=cache_dir, adapters=adapters)
    assert r1 == r2
    assert calls == 1  # Normalized query reused same entry (no duplicate cache file)
    assert len(list(cache_dir.glob("scholarly_*.json"))) == 1

    # Expired TTL forces refresh
    cache_file = next(cache_dir.glob("scholarly_*.json"))
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    data["cached_at"] = time.time() - 10 * 86400
    cache_file.write_text(json.dumps(data), encoding="utf-8")

    search_multi_source("quantum computing", sources=("openalex",), cache_dir=cache_dir, ttl_seconds=3600, adapters=adapters)
    assert calls == 2


def test_prune_shared_cache_removes_expired_enforces_cap_and_protects_active(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()

    quota = cache_dir / "provider_quota.json"
    quota.write_text("{}", encoding="utf-8")
    legacy = cache_dir / "llm_legacy_untagged.json"
    legacy.write_text(json.dumps({"response": {"ok": True}}), encoding="utf-8")

    # Active (fresh) temp file must NOT be deleted; stale temp (>1h) MUST be deleted.
    active_tmp = cache_dir / "scholarly_active.tmp"
    active_tmp.write_text("writing...", encoding="utf-8")
    stale_tmp = cache_dir / "scholarly_stale.tmp"
    stale_tmp.write_text("abandoned", encoding="utf-8")
    os.utime(stale_tmp, (now - 7200, now - 7200))

    # 1 expired scholarly cache entry + 5 fresh entries (cap=3)
    expired = cache_dir / "scholarly_expired.json"
    expired.write_text(json.dumps({"cached_at": now - 10 * 86400, "results": [{"t": "old"}]}), encoding="utf-8")
    for i in range(5):
        f = cache_dir / f"scholarly_fresh_{i}.json"
        f.write_text(json.dumps({"cached_at": now - (50 - i), "results": [{"t": i}]}), encoding="utf-8")

    report = prune_shared_cache(cache_dir, ttl_seconds=7 * 86400, max_entries=3, max_bytes=10 * 1024 * 1024, now=now)
    assert report["temp_removed_count"] == 1
    assert report["expired_count"] == 1
    assert report["evicted_count"] == 2
    assert not stale_tmp.exists()
    assert active_tmp.is_file()
    assert not expired.exists()
    assert len(list(cache_dir.glob("scholarly_*.json"))) == 3
    assert quota.is_file()
    assert legacy.is_file()


def test_repeated_uploads_keep_cache_bounded(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CITEGUARD_SCHOLARLY_CACHE_MAX_ENTRIES", "5")
    monkeypatch.setenv("CITEGUARD_SCHOLARLY_CACHE_TTL_DAYS", "7")
    d = _dirs(tmp_path)
    quota = d["cache"] / "provider_quota.json"
    quota.write_text("{}", encoding="utf-8")

    now = time.time()
    # Simulate 6 sequential paper uploads, each generating paper-specific + scholarly cache entries
    for idx in range(6):
        pdf, jsn, llm = _make_paper(d, f"paper_{idx}", f"sha_{idx}")
        for k in range(3):
            sf = d["cache"] / f"scholarly_p{idx}_{k}.json"
            sf.write_text(json.dumps({"cached_at": now + idx * 10 + k, "results": [{"i": idx, "k": k}]}), encoding="utf-8")
        reg = register_paper_and_prune(
            namespace="local",
            source_sha256=f"sha_{idx}",
            original_filename=f"paper_{idx}.pdf",
            stored_pdf_path=pdf,
            processed_json_path=jsn,
            uploads_dir=d["uploads"],
            processed_dir=d["processed"],
            checkpoint_dir=d["checkpoints"],
            cache_dir=d["cache"],
        )
        assert reg["registered"] is True

    # Only the 6th paper's PDF, JSON, and paper-specific LLM cache remain
    assert len(list(d["uploads"].glob("*.pdf"))) == 1
    assert len(list(d["processed"].glob("*.json"))) == 1
    assert len(list(d["cache"].glob("llm_*.json"))) == 1
    assert (d["cache"] / "llm_paper_5.json").is_file()
    # Shared scholarly cache strictly bounded at cap=5 (not 18!)
    assert len(list(d["cache"].glob("scholarly_*.json"))) == 5
    assert quota.is_file()

    # Storage summary reports exact breakdown without leaking content
    summary = get_storage_summary(d["processed"], namespace="local", cache_dir=d["cache"])
    c_info = summary["cache"]
    assert c_info["paper_cache_files"] == 1
    assert c_info["shared_scholarly_files"] == 5
    assert c_info["shared_quota_files"] == 1
    assert c_info["total_cache_files"] == 7
    assert summary["last_cache_cleanup"]["evicted_count"] >= 1


def test_cache_breakdown_separates_legacy_untagged(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "llm_cur.json").write_text(json.dumps({"source_sha256": "cur_sha", "response": {}}), encoding="utf-8")
    (cache_dir / "llm_legacy.json").write_text(json.dumps({"response": {}}), encoding="utf-8")
    (cache_dir / "scholarly_1.json").write_text(json.dumps({"cached_at": time.time(), "results": []}), encoding="utf-8")
    (cache_dir / "provider_quota.json").write_text("{}", encoding="utf-8")

    bd = get_cache_storage_breakdown(cache_dir, current_source_sha256="cur_sha")
    assert bd["paper_cache_files"] == 1
    assert bd["legacy_untagged_llm_files"] == 1
    assert bd["shared_scholarly_files"] == 1
    assert bd["shared_quota_files"] == 1
    assert bd["total_cache_files"] == 4
