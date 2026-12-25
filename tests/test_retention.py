"""Tests for per-user/session automatic single-research-paper storage retention."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from modules.pdf_processing.retention import (
    DEFAULT_MAX_PAPERS,
    can_access_result_path,
    get_storage_summary,
    list_retained_papers,
    register_paper_and_prune,
    retry_pending_cleanup,
)


def _create_paper_files(
    dirs: dict[str, Path],
    name: str,
    paper_hash: str,
) -> tuple[Path, Path, Path, Path, Path]:
    pdf = dirs["uploads"] / f"{name}.pdf"
    jsn = dirs["processed"] / f"{name}.json"
    chk = dirs["checkpoints"] / f"stage3a_{name}.json"
    llm = dirs["cache"] / f"llm_{name}.json"
    rpt = dirs["processed"] / f"{name}_report.md"

    pdf.write_bytes(b"%PDF-1.4-" + name.encode("utf-8"))
    jsn.write_text(
        json.dumps({"document": {"original_filename": f"{name}.pdf"}, "source_sha256": paper_hash}),
        encoding="utf-8",
    )
    chk.write_text(json.dumps({"source_sha256": paper_hash, "atomic_claims": []}), encoding="utf-8")
    llm.write_text(json.dumps({"source_sha256": paper_hash, "response": {"ok": True}}), encoding="utf-8")
    rpt.write_text(f"# Report for {name}\n", encoding="utf-8")
    return pdf, jsn, chk, llm, rpt


def _dirs(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for k in ("uploads", "processed", "checkpoints", "cache"):
        d = tmp_path / k
        d.mkdir(parents=True, exist_ok=True)
        out[k] = d
    return out


def test_default_max_papers_is_one():
    assert DEFAULT_MAX_PAPERS == 1


def test_single_paper_lifecycle_first_second_third_upload(tmp_path: Path):
    d = _dirs(tmp_path)

    # Shared provider quota file and untagged legacy cache MUST be preserved
    quota_file = d["cache"] / "quota_state.json"
    quota_file.write_text(json.dumps({"groq": {"requests": 5}}), encoding="utf-8")
    untagged_llm = d["cache"] / "llm_untagged_legacy.json"
    untagged_llm.write_text(json.dumps({"response": {"ok": True}}), encoding="utf-8")

    # 1st upload: retains Paper A only
    a = _create_paper_files(d, "paperA", "ha")
    r1 = register_paper_and_prune(
        namespace="local",
        source_sha256="ha",
        original_filename="paperA.pdf",
        stored_pdf_path=a[0],
        processed_json_path=a[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
        paper_id="doc_a",
        page_count=4,
        processing_status="completed",
        verification_status="completed",
        report_paths=[a[4]],
    )
    assert r1["registered"] is True
    assert r1["retained_count"] == 1
    assert r1["evicted_papers"] == []
    assert all(f.is_file() for f in a)

    # 2nd upload: Paper B replaces Paper A; all of Paper A's data deleted
    b = _create_paper_files(d, "paperB", "hb")
    r2 = register_paper_and_prune(
        namespace="local",
        source_sha256="hb",
        original_filename="paperB.pdf",
        stored_pdf_path=b[0],
        processed_json_path=b[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
        paper_id="doc_b",
        page_count=8,
        processing_status="completed",
        verification_status="not_run",
        report_paths=[b[4]],
    )
    assert r2["retained_count"] == 1
    assert r2["evicted_papers"] == ["paperA.pdf"]
    assert r2["cleanup_errors"] == []
    assert all(not f.exists() for f in a)
    assert all(f.is_file() for f in b)
    assert quota_file.is_file()
    assert untagged_llm.is_file()

    # 3rd upload: Paper C replaces Paper B; only Paper C remains
    c = _create_paper_files(d, "paperC", "hc")
    r3 = register_paper_and_prune(
        namespace="local",
        source_sha256="hc",
        original_filename="paperC.pdf",
        stored_pdf_path=c[0],
        processed_json_path=c[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
        paper_id="doc_c",
        page_count=12,
        processing_status="completed",
        verification_status="completed",
        report_paths=[c[4]],
    )
    assert r3["retained_count"] == 1
    assert r3["evicted_papers"] == ["paperB.pdf"]
    assert r3["cleanup_errors"] == []
    assert all(not f.exists() for f in b)
    assert all(f.is_file() for f in c)
    assert quota_file.is_file()
    assert untagged_llm.is_file()

    # Verify manifest persists across "restart" (fresh read from disk)
    retained = list_retained_papers(d["processed"], namespace="local")
    assert len(retained) == 1
    assert retained[0]["original_filename"] == "paperC.pdf"
    assert retained[0]["paper_id"] == "doc_c"

    # Current paper JSON & report remain accessible
    assert can_access_result_path(c[1], d["processed"], namespace="local") is True
    assert can_access_result_path(c[4], d["processed"], namespace="local") is True
    assert can_access_result_path(b[1], d["processed"], namespace="local") is False

    # Verify accurate, deduplicated storage summary (no previous_paper key)
    summary = get_storage_summary(d["processed"], namespace="local")
    assert "previous_paper" not in summary
    assert summary["retained_count"] == 1
    assert summary["max_papers"] == 1
    cur = summary["current_paper"]
    assert cur is not None
    assert cur["original_filename"] == "paperC.pdf"
    assert cur["paper_id"] == "doc_c"
    assert cur["page_count"] == 12
    assert cur["processing_status"] == "completed"
    assert cur["verification_status"] == "completed"
    assert cur["uploaded_at"]
    expected_bytes = sum(f.stat().st_size for f in c)
    assert summary["total_bytes"] == expected_bytes


def test_failed_and_invalid_upload_do_not_delete_existing_paper(tmp_path: Path):
    d = _dirs(tmp_path)
    p1 = _create_paper_files(d, "paper1", "h1")
    register_paper_and_prune(
        namespace="local",
        source_sha256="h1",
        original_filename="paper1.pdf",
        stored_pdf_path=p1[0],
        processed_json_path=p1[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
    )

    # Missing files simulate failed upload / invalid PDF rejection before save
    res = register_paper_and_prune(
        namespace="local",
        source_sha256="h_bad",
        original_filename="broken.pdf",
        stored_pdf_path=d["uploads"] / "missing.pdf",
        processed_json_path=d["processed"] / "missing.json",
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
    )
    assert res["registered"] is False
    assert res["cleanup_errors"]
    assert all(f.is_file() for f in p1)
    assert len(list_retained_papers(d["processed"], namespace="local")) == 1


def test_cleanup_failure_is_reported_and_recoverable(tmp_path: Path, monkeypatch):
    d = _dirs(tmp_path)
    p1 = _create_paper_files(d, "paper1", "h1")
    p2 = _create_paper_files(d, "paper2", "h2")

    register_paper_and_prune(
        namespace="local",
        source_sha256="h1",
        original_filename="paper1.pdf",
        stored_pdf_path=p1[0],
        processed_json_path=p1[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
    )

    real_unlink = Path.unlink

    def _fail_on_p1_pdf(self: Path, missing_ok: bool = False) -> None:
        if self.name == "paper1.pdf":
            raise PermissionError("simulated file lock")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_on_p1_pdf)
    r2 = register_paper_and_prune(
        namespace="local",
        source_sha256="h2",
        original_filename="paper2.pdf",
        stored_pdf_path=p2[0],
        processed_json_path=p2[1],
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
    )
    assert r2["registered"] is True
    assert any("paper1.pdf" in e for e in r2["cleanup_errors"])
    assert r2["pending_cleanup_count"] == 1
    assert p1[0].is_file()  # Still locked on disk

    # Lock clears -> retry_pending_cleanup recovers and removes the old file
    monkeypatch.setattr(Path, "unlink", real_unlink)
    retry = retry_pending_cleanup(
        namespace="local",
        uploads_dir=d["uploads"],
        processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"],
        cache_dir=d["cache"],
    )
    assert retry["pending_cleanup_count"] == 0
    assert retry["cleanup_errors"] == []
    assert not p1[0].exists()
    assert all(f.is_file() for f in p2)


def test_multi_user_namespaces_are_isolated_and_protected(tmp_path: Path):
    d = _dirs(tmp_path)
    a1 = _create_paper_files(d, "a1", "ha1")
    a2 = _create_paper_files(d, "a2", "ha2")
    b1 = _create_paper_files(d, "b1", "hb1")

    register_paper_and_prune(
        namespace="user_alice", source_sha256="ha1", original_filename="a1.pdf",
        stored_pdf_path=a1[0], processed_json_path=a1[1],
        uploads_dir=d["uploads"], processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"], cache_dir=d["cache"],
        report_paths=[a1[4]],
    )
    register_paper_and_prune(
        namespace="user_bob", source_sha256="hb1", original_filename="b1.pdf",
        stored_pdf_path=b1[0], processed_json_path=b1[1],
        uploads_dir=d["uploads"], processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"], cache_dir=d["cache"],
        report_paths=[b1[4]],
    )
    # Alice's 2nd upload deletes Alice's a1, never Bob's b1
    register_paper_and_prune(
        namespace="user_alice", source_sha256="ha2", original_filename="a2.pdf",
        stored_pdf_path=a2[0], processed_json_path=a2[1],
        uploads_dir=d["uploads"], processed_dir=d["processed"],
        checkpoint_dir=d["checkpoints"], cache_dir=d["cache"],
        report_paths=[a2[4]],
    )

    assert all(not f.exists() for f in a1)
    assert all(f.is_file() for f in a2)
    assert all(f.is_file() for f in b1)

    assert can_access_result_path(b1[1], d["processed"], namespace="user_bob") is True
    assert can_access_result_path(b1[1], d["processed"], namespace="user_alice") is False
    assert can_access_result_path(a2[1], d["processed"], namespace="user_bob") is False


def test_public_benchmark_and_env_files_are_never_deleted(tmp_path: Path):
    d = _dirs(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("CITEGUARD_LLM_PROVIDER=none\n", encoding="utf-8")
    bench_file = tmp_path / "benchmarks.json"
    bench_file.write_text("{}", encoding="utf-8")

    p1 = _create_paper_files(d, "p1", "h1")
    p2 = _create_paper_files(d, "p2", "h2")

    register_paper_and_prune(
        namespace="local", source_sha256="h1", original_filename="p1.pdf",
        stored_pdf_path=p1[0], processed_json_path=p1[1],
        uploads_dir=d["uploads"], processed_dir=d["processed"],
        extra_temp_paths=[env_file, bench_file],
    )
    res = register_paper_and_prune(
        namespace="local", source_sha256="h2", original_filename="p2.pdf",
        stored_pdf_path=p2[0], processed_json_path=p2[1],
        uploads_dir=d["uploads"], processed_dir=d["processed"],
    )
    assert env_file.is_file()
    assert bench_file.is_file()
    assert any("Skipped unsafe path" in msg for msg in res["cleanup_errors"])


def test_simultaneous_uploads_do_not_corrupt_manifest(tmp_path: Path):
    d = _dirs(tmp_path)
    papers = [_create_paper_files(d, f"conc_{i}", f"hc_{i}") for i in range(6)]
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        files = papers[idx]
        try:
            register_paper_and_prune(
                namespace="local",
                source_sha256=f"hc_{idx}",
                original_filename=f"conc_{idx}.pdf",
                stored_pdf_path=files[0],
                processed_json_path=files[1],
                uploads_dir=d["uploads"],
                processed_dir=d["processed"],
                checkpoint_dir=d["checkpoints"],
                cache_dir=d["cache"],
            )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    retained = list_retained_papers(d["processed"], namespace="local")
    assert len(retained) == 1
    assert Path(retained[0]["stored_pdf_path"]).is_file()
    assert Path(retained[0]["processed_json_path"]).is_file()
