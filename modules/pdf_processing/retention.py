"""Automatic per-user/session single-research-paper retention policy (no database).

Guarantees:
- Retains at most `max_papers` (default 1): ONLY the currently uploaded research paper.
- Deletes the previous paper ONLY AFTER the new paper's PDF and processed JSON are saved.
- Tracks failed deletions in `pending_cleanup` so cleanup is reported and recoverable across restarts.
- Uses a per-namespace lock + atomic manifest replacement (`.tmp` -> replace) to prevent corruption.
- Protects files referenced by the retained paper or any other user/session namespace.
- Never deletes outside allowed data directories (never touches .env, benchmarks, quota files, or source code).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MAX_PAPERS = 1
_SAFE_NS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_LOCKS_GUARD = threading.Lock()
_NS_LOCKS: dict[str, threading.Lock] = {}


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, str(default))))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def prune_shared_cache(
    cache_dir: Path | None,
    *,
    ttl_seconds: float | None = None,
    max_entries: int | None = None,
    max_bytes: int | None = None,
    stale_tmp_seconds: float = 3600.0,
    protected_paths: set[str] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Enforce TTL and size/count caps on reusable scholarly cache + stale .tmp files.

    Never deletes:
    - provider_quota.json (shared provider quota tracking)
    - .gitkeep
    - untagged legacy llm_*.json files
    - files listed in `protected_paths`
    - files outside `cache_dir`
    """
    result: dict[str, Any] = {
        "deleted_files": [],
        "expired_count": 0,
        "evicted_count": 0,
        "temp_removed_count": 0,
        "cleanup_errors": [],
    }
    if not cache_dir or not cache_dir.is_dir():
        return result

    t_now = time.time() if now is None else now
    ttl = _env_float("CITEGUARD_SCHOLARLY_CACHE_TTL_DAYS", 7.0) * 86400.0 if ttl_seconds is None else max(0.0, ttl_seconds)
    cap_entries = _env_int("CITEGUARD_SCHOLARLY_CACHE_MAX_ENTRIES", 100) if max_entries is None else max(0, max_entries)
    cap_bytes = int(_env_float("CITEGUARD_SCHOLARLY_CACHE_MAX_MB", 10.0) * 1024 * 1024) if max_bytes is None else max(0, max_bytes)
    protected = protected_paths or set()

    # 1. Remove abandoned *.tmp files (older than stale_tmp_seconds)
    for tmp_path in list(cache_dir.glob("*.tmp")):
        if not tmp_path.is_file() or not _is_within_allowed_dirs(tmp_path, [cache_dir]):
            continue
        try:
            key = str(tmp_path.resolve())
            if key in protected:
                continue
            age = t_now - tmp_path.stat().st_mtime
            if age >= stale_tmp_seconds:
                tmp_path.unlink()
                result["deleted_files"].append(str(tmp_path))
                result["temp_removed_count"] += 1
        except OSError as error:
            result["cleanup_errors"].append(f"Could not delete temp file {tmp_path.name}: {error}")

    # 2. Scan scholarly_*.json entries
    entries: list[tuple[float, int, Path]] = []
    for path in list(cache_dir.glob("scholarly_*.json")):
        if not path.is_file() or not _is_within_allowed_dirs(path, [cache_dir]):
            continue
        try:
            key = str(path.resolve())
            if key in protected:
                continue
            stat = path.stat()
            cached_at = stat.st_mtime
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("cached_at"), (int, float)):
                    cached_at = float(raw["cached_at"])
            except (OSError, json.JSONDecodeError):
                # Corrupt file -> expire immediately
                cached_at = 0.0
            if ttl > 0 and (t_now - cached_at) > ttl:
                try:
                    path.unlink()
                    result["deleted_files"].append(str(path))
                    result["expired_count"] += 1
                except OSError as error:
                    result["cleanup_errors"].append(f"Could not delete expired cache {path.name}: {error}")
                continue
            entries.append((cached_at, stat.st_size, path))
        except OSError:
            continue

    # 3. Evict oldest entries until both count and byte caps are satisfied
    entries.sort(key=lambda item: item[0])  # oldest first
    total_bytes = sum(item[1] for item in entries)
    while entries and (len(entries) > cap_entries or (cap_bytes > 0 and total_bytes > cap_bytes)):
        _, sz, victim = entries.pop(0)
        try:
            victim.unlink()
            result["deleted_files"].append(str(victim))
            result["evicted_count"] += 1
            total_bytes -= sz
        except OSError as error:
            result["cleanup_errors"].append(f"Could not evict cache {victim.name}: {error}")

    return result


def get_cache_storage_breakdown(
    cache_dir: Path | None,
    *,
    current_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Return exact cache breakdown without exposing contents or secrets."""
    out = {
        "paper_cache_files": 0,
        "paper_cache_bytes": 0,
        "other_tagged_llm_files": 0,
        "other_tagged_llm_bytes": 0,
        "legacy_untagged_llm_files": 0,
        "legacy_untagged_llm_bytes": 0,
        "shared_scholarly_files": 0,
        "shared_scholarly_bytes": 0,
        "shared_quota_files": 0,
        "shared_quota_bytes": 0,
        "total_cache_files": 0,
        "total_cache_bytes": 0,
        "total_cache_mb": 0.0,
    }
    if not cache_dir or not cache_dir.is_dir():
        return out

    seen: set[str] = set()
    for p in cache_dir.iterdir():
        if not p.is_file() or p.name == ".gitkeep":
            continue
        try:
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            sz = p.stat().st_size
        except OSError:
            continue
        out["total_cache_files"] += 1
        out["total_cache_bytes"] += sz

        if p.name.startswith("scholarly_") and p.suffix == ".json":
            out["shared_scholarly_files"] += 1
            out["shared_scholarly_bytes"] += sz
        elif p.name.startswith("provider_") and p.suffix == ".json":
            out["shared_quota_files"] += 1
            out["shared_quota_bytes"] += sz
        elif p.name.startswith("llm_") and p.suffix == ".json":
            sha = None
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    sha = raw.get("source_sha256")
            except (OSError, json.JSONDecodeError):
                sha = None
            if sha and current_source_sha256 and sha == current_source_sha256:
                out["paper_cache_files"] += 1
                out["paper_cache_bytes"] += sz
            elif sha:
                out["other_tagged_llm_files"] += 1
                out["other_tagged_llm_bytes"] += sz
            else:
                out["legacy_untagged_llm_files"] += 1
                out["legacy_untagged_llm_bytes"] += sz

    out["total_cache_mb"] = round(out["total_cache_bytes"] / (1024 * 1024), 2)
    return out


def _get_ns_lock(namespace: str) -> threading.Lock:
    key = sanitize_namespace(namespace)
    with _LOCKS_GUARD:
        if key not in _NS_LOCKS:
            _NS_LOCKS[key] = threading.Lock()
        return _NS_LOCKS[key]


def sanitize_namespace(namespace: str | None) -> str:
    """Normalize a user/session namespace to prevent path traversal."""
    raw = (namespace or "").strip()
    if not raw:
        raw = os.getenv("CITEGUARD_STORAGE_NAMESPACE", "local").strip() or "local"
    cleaned = _SAFE_NS_RE.sub("_", raw).strip("_-")
    return (cleaned or "local")[:64]


def _manifest_dir(processed_dir: Path) -> Path:
    return processed_dir / ".retention"


def _manifest_path(processed_dir: Path, namespace: str) -> Path:
    safe_ns = sanitize_namespace(namespace)
    return _manifest_dir(processed_dir) / f"{safe_ns}.json"


def _load_manifest(path: Path, namespace: str) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("papers"), list):
                data.setdefault("pending_cleanup", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "namespace": sanitize_namespace(namespace),
        "max_papers": DEFAULT_MAX_PAPERS,
        "papers": [],
        "pending_cleanup": [],
    }


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _is_within_allowed_dirs(target: Path, allowed_dirs: list[Path]) -> bool:
    try:
        resolved = target.resolve()
    except OSError:
        return False
    for d in allowed_dirs:
        if d is None:
            continue
        try:
            root = d.resolve()
            if resolved.is_relative_to(root) and resolved != root:
                return True
        except (OSError, ValueError):
            continue
    return False


def find_paper_checkpoints(checkpoint_dir: Path | None, source_sha256: str) -> list[str]:
    """Locate Stage 3A checkpoint files belonging to a specific paper content hash."""
    if not checkpoint_dir or not checkpoint_dir.is_dir() or not source_sha256:
        return []
    matches: list[str] = []
    for path in checkpoint_dir.glob("stage3a_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("source_sha256") == source_sha256:
                matches.append(str(path))
        except (OSError, json.JSONDecodeError):
            continue
    return matches


def find_paper_llm_caches(cache_dir: Path | None, source_sha256: str) -> list[str]:
    """Locate paper-specific LLM cache files reliably tagged with source_sha256."""
    if not cache_dir or not cache_dir.is_dir() or not source_sha256:
        return []
    matches: list[str] = []
    for path in cache_dir.glob("llm_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("source_sha256") == source_sha256:
                matches.append(str(path))
        except (OSError, json.JSONDecodeError):
            continue
    return matches


def _collect_entry_paths(entry: dict[str, Any]) -> list[Path]:
    raw_paths: list[str] = []
    for key in ("stored_pdf_path", "processed_json_path"):
        val = entry.get(key)
        if isinstance(val, str) and val:
            raw_paths.append(val)
    for key in ("checkpoint_paths", "llm_cache_paths", "report_paths", "temp_paths"):
        vals = entry.get(key) or []
        if isinstance(vals, list):
            raw_paths.extend(str(v) for v in vals if v)
    return [Path(p) for p in raw_paths]


def _all_other_protected_paths(processed_dir: Path, current_manifest: Path) -> set[str]:
    """Protect every path still referenced by any other user/session namespace."""
    protected: set[str] = set()
    mf_dir = _manifest_dir(processed_dir)
    if not mf_dir.is_dir():
        return protected
    for mf in mf_dir.glob("*.json"):
        try:
            if mf.resolve() == current_manifest.resolve():
                continue
        except OSError:
            continue
        data = _load_manifest(mf, mf.stem)
        for entry in data.get("papers", []):
            if isinstance(entry, dict):
                for p in _collect_entry_paths(entry):
                    try:
                        protected.add(str(p.resolve()))
                    except OSError:
                        protected.add(str(p))
    return protected


def _delete_candidates(
    candidates: list[Path],
    *,
    protected: set[str],
    allowed_dirs: list[Path],
) -> tuple[list[str], list[str], list[str]]:
    """Delete safe candidate paths and return (deleted, errors, retryable_failed_paths)."""
    deleted_files: list[str] = []
    cleanup_errors: list[str] = []
    failed_paths: list[str] = []
    seen_cand: set[str] = set()

    for path in candidates:
        if path.name == ".gitkeep":
            continue
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen_cand or key in protected:
            continue
        seen_cand.add(key)

        if not _is_within_allowed_dirs(path, allowed_dirs):
            cleanup_errors.append(f"Skipped unsafe path outside data directory: {path.name}")
            continue

        if path.is_file():
            try:
                path.unlink()
                deleted_files.append(str(path))
            except OSError as error:
                cleanup_errors.append(f"Could not delete {path.name}: {error}")
                failed_paths.append(str(path))

        # Clean up any leftover .tmp sibling
        tmp_sibling = path.with_suffix(path.suffix + ".tmp")
        if tmp_sibling.is_file() and _is_within_allowed_dirs(tmp_sibling, allowed_dirs):
            try:
                tmp_sibling.unlink()
                deleted_files.append(str(tmp_sibling))
            except OSError as error:
                cleanup_errors.append(f"Could not delete {tmp_sibling.name}: {error}")
                failed_paths.append(str(tmp_sibling))

    return deleted_files, cleanup_errors, failed_paths


def register_paper_and_prune(
    *,
    namespace: str = "local",
    source_sha256: str,
    original_filename: str,
    stored_pdf_path: Path,
    processed_json_path: Path,
    uploads_dir: Path,
    processed_dir: Path,
    checkpoint_dir: Path | None = None,
    cache_dir: Path | None = None,
    paper_id: str | None = None,
    page_count: int | None = None,
    processing_status: str = "completed",
    verification_status: str = "not_run",
    report_paths: list[Path] | None = None,
    extra_temp_paths: list[Path] | None = None,
    max_papers: int = DEFAULT_MAX_PAPERS,
) -> dict[str, Any]:
    """Register a newly saved paper and prune entries older than `max_papers` (default 1).

    Must only be called AFTER `stored_pdf_path` and `processed_json_path` exist on disk.
    """
    if not stored_pdf_path.is_file() or not processed_json_path.is_file():
        return {
            "registered": False,
            "retained_count": 0,
            "evicted_papers": [],
            "deleted_files": [],
            "cleanup_errors": [
                "Cannot register paper before both PDF and processed JSON are saved on disk."
            ],
            "pending_cleanup_count": 0,
        }

    ns = sanitize_namespace(namespace)
    max_keep = max(1, int(max_papers))
    lock = _get_ns_lock(ns)

    with lock:
        mf_path = _manifest_path(processed_dir, ns)
        manifest = _load_manifest(mf_path, ns)

        existing_papers: list[dict[str, Any]] = [
            p for p in manifest.get("papers", []) if isinstance(p, dict)
        ]
        pending_cleanup: list[str] = [
            str(p) for p in manifest.get("pending_cleanup", []) if isinstance(p, str) and p
        ]

        checkpoints = find_paper_checkpoints(checkpoint_dir, source_sha256)
        llm_caches = find_paper_llm_caches(cache_dir, source_sha256)
        now_ts = time.time()
        new_entry: dict[str, Any] = {
            "namespace": ns,
            "paper_id": (paper_id or source_sha256[:12]).strip(),
            "source_sha256": source_sha256,
            "original_filename": original_filename,
            "stored_pdf_path": str(stored_pdf_path),
            "processed_json_path": str(processed_json_path),
            "checkpoint_paths": checkpoints,
            "llm_cache_paths": llm_caches,
            "report_paths": [str(p) for p in (report_paths or [])],
            "temp_paths": [str(p) for p in (extra_temp_paths or [])],
            "page_count": page_count,
            "processing_status": processing_status,
            "verification_status": verification_status,
            "created_at": now_ts,
            "uploaded_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        }

        # If the exact same paper hash already existed in this namespace, move it to
        # the newest position and queue its superseded files for cleanup.
        superseded: list[dict[str, Any]] = [
            p for p in existing_papers if p.get("source_sha256") == source_sha256
        ]
        remaining = [
            p for p in existing_papers if p.get("source_sha256") != source_sha256
        ]
        updated_list = remaining + [new_entry]

        evicted_old = updated_list[:-max_keep] if len(updated_list) > max_keep else []
        retained = updated_list[-max_keep:]

        # Build strict protection set from retained entries + all other namespaces.
        protected: set[str] = _all_other_protected_paths(processed_dir, mf_path)
        for entry in retained:
            for p in _collect_entry_paths(entry):
                try:
                    protected.add(str(p.resolve()))
                except OSError:
                    protected.add(str(p))

        allowed_dirs = [
            d for d in (uploads_dir, processed_dir, checkpoint_dir, cache_dir) if d is not None
        ]

        # Collect candidates from previously failed cleanups + newly evicted + superseded entries.
        candidates: list[Path] = [Path(p) for p in pending_cleanup]
        retained_hashes = {str(r.get("source_sha256") or "") for r in retained}

        for old_entry in evicted_old + superseded:
            old_hash = str(old_entry.get("source_sha256") or "")
            candidates.extend(_collect_entry_paths(old_entry))
            if old_hash and old_hash not in retained_hashes:
                candidates.extend(Path(p) for p in find_paper_checkpoints(checkpoint_dir, old_hash))
                candidates.extend(Path(p) for p in find_paper_llm_caches(cache_dir, old_hash))

        deleted_files, cleanup_errors, failed_paths = _delete_candidates(
            candidates,
            protected=protected,
            allowed_dirs=allowed_dirs,
        )

        # Also enforce TTL + size/count limits on reusable shared cache + stale .tmp files.
        shared_report = prune_shared_cache(
            cache_dir,
            protected_paths=protected,
        )
        deleted_files.extend(shared_report["deleted_files"])
        cleanup_errors.extend(shared_report["cleanup_errors"])

        # Persist updated manifest atomically (including any failed deletions for recovery).
        manifest["namespace"] = ns
        manifest["max_papers"] = max_keep
        manifest["papers"] = retained
        manifest["pending_cleanup"] = sorted(set(failed_paths))
        manifest["last_cache_cleanup"] = {
            "expired_count": shared_report["expired_count"],
            "evicted_count": shared_report["evicted_count"],
            "temp_removed_count": shared_report["temp_removed_count"],
            "total_deleted_count": len(deleted_files),
            "timestamp": now_ts,
        }
        _save_manifest(mf_path, manifest)

        return {
            "registered": True,
            "namespace": ns,
            "paper_id": new_entry["paper_id"],
            "retained_count": len(retained),
            "evicted_papers": [e.get("original_filename") for e in evicted_old],
            "deleted_files": deleted_files,
            "cleanup_errors": cleanup_errors,
            "pending_cleanup_count": len(manifest["pending_cleanup"]),
            "cache_cleanup": manifest["last_cache_cleanup"],
        }


def retry_pending_cleanup(
    *,
    namespace: str = "local",
    uploads_dir: Path,
    processed_dir: Path,
    checkpoint_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Retry any previously failed deletions recorded in the namespace manifest."""
    ns = sanitize_namespace(namespace)
    lock = _get_ns_lock(ns)
    with lock:
        mf_path = _manifest_path(processed_dir, ns)
        if not mf_path.is_file():
            return {"deleted_files": [], "cleanup_errors": [], "pending_cleanup_count": 0}
        manifest = _load_manifest(mf_path, ns)
        pending = [Path(p) for p in manifest.get("pending_cleanup", []) if isinstance(p, str) and p]
        if not pending:
            return {"deleted_files": [], "cleanup_errors": [], "pending_cleanup_count": 0}

        protected = _all_other_protected_paths(processed_dir, mf_path)
        for entry in manifest.get("papers", []):
            if isinstance(entry, dict):
                for p in _collect_entry_paths(entry):
                    try:
                        protected.add(str(p.resolve()))
                    except OSError:
                        protected.add(str(p))

        allowed_dirs = [
            d for d in (uploads_dir, processed_dir, checkpoint_dir, cache_dir) if d is not None
        ]
        deleted_files, cleanup_errors, failed_paths = _delete_candidates(
            pending,
            protected=protected,
            allowed_dirs=allowed_dirs,
        )
        manifest["pending_cleanup"] = sorted(set(failed_paths))
        _save_manifest(mf_path, manifest)
        return {
            "deleted_files": deleted_files,
            "cleanup_errors": cleanup_errors,
            "pending_cleanup_count": len(manifest["pending_cleanup"]),
        }


def list_retained_papers(
    processed_dir: Path,
    *,
    namespace: str = "local",
) -> list[dict[str, Any]]:
    """Return retained papers for `namespace` ordered newest-first."""
    mf_path = _manifest_path(processed_dir, namespace)
    if not mf_path.is_file():
        return []
    manifest = _load_manifest(mf_path, namespace)
    papers = [p for p in manifest.get("papers", []) if isinstance(p, dict)]
    return list(reversed(papers))


def can_access_result_path(
    result_path: Path,
    processed_dir: Path,
    *,
    namespace: str = "local",
) -> bool:
    """Verify `result_path` belongs to `namespace`'s currently retained paper."""
    try:
        target = str(result_path.resolve())
    except OSError:
        return False
    for entry in list_retained_papers(processed_dir, namespace=namespace):
        for p in _collect_entry_paths(entry):
            try:
                if str(p.resolve()) == target:
                    return True
            except OSError:
                continue
    return False


def get_storage_summary(
    processed_dir: Path,
    *,
    namespace: str = "local",
    cache_dir: Path | None = None,
    max_papers: int = DEFAULT_MAX_PAPERS,
) -> dict[str, Any]:
    """Return accurate, deduplicated storage summary for the current paper & cache in `namespace`."""
    mf_path = _manifest_path(processed_dir, namespace)
    manifest = _load_manifest(mf_path, namespace) if mf_path.is_file() else {}
    pending_count = len(manifest.get("pending_cleanup", []) or [])
    last_cache_cleanup = manifest.get("last_cache_cleanup") or {}
    retained = list_retained_papers(processed_dir, namespace=namespace)

    total_bytes = 0
    seen_files: set[str] = set()
    current_entry = retained[0] if retained else None
    current_summary: dict[str, Any] | None = None

    if current_entry:
        for p in _collect_entry_paths(current_entry):
            if not p.is_file():
                continue
            try:
                key = str(p.resolve())
            except OSError:
                key = str(p)
            if key in seen_files:
                continue
            seen_files.add(key)
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
        current_summary = {
            "paper_id": current_entry.get("paper_id") or str(current_entry.get("source_sha256") or "")[:12],
            "original_filename": current_entry.get("original_filename"),
            "source_sha256": current_entry.get("source_sha256"),
            "page_count": current_entry.get("page_count"),
            "processing_status": current_entry.get("processing_status", "completed"),
            "verification_status": current_entry.get("verification_status", "not_run"),
            "uploaded_at": current_entry.get("uploaded_at"),
            "created_at": current_entry.get("created_at"),
            "stored_pdf_exists": Path(current_entry.get("stored_pdf_path", "")).is_file(),
            "processed_json_exists": Path(current_entry.get("processed_json_path", "")).is_file(),
            "file_count": len(seen_files),
            "bytes": total_bytes,
            "kb": round(total_bytes / 1024, 1),
            "mb": round(total_bytes / (1024 * 1024), 2),
        }

    cur_sha = current_summary.get("source_sha256") if current_summary else None
    cache_breakdown = get_cache_storage_breakdown(cache_dir, current_source_sha256=cur_sha)

    return {
        "namespace": sanitize_namespace(namespace),
        "max_papers": max_papers,
        "retained_count": min(len(retained), max_papers),
        "current_paper": current_summary,
        "pending_cleanup_count": pending_count,
        "cache": cache_breakdown,
        "last_cache_cleanup": last_cache_cleanup,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }
