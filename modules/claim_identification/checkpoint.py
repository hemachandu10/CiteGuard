"""Persistent Stage 3A batch checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def configuration_key(
    source_sha256: str,
    provider: str,
    model: str,
    base_url: str,
    batch_size: int,
    pilot_sentence_limit: int | None,
    filter_version: str = "none",
) -> str:
    canonical = {
        "source_sha256": source_sha256,
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "batch_size": batch_size,
        "pilot_sentence_limit": pilot_sentence_limit,
        "filter_version": filter_version,
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_path(directory: Path, key: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"stage3a_{key}.json"


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def migrate_legacy_result(
    result: dict[str, Any],
    result_path: Path,
    uploads_directory: Path,
) -> dict[str, Any]:
    """Add reliable content-hash metadata without guessing for legacy records."""
    if "source_sha256" in result:
        if result.get("source_sha256") is None:
            result["legacy_metadata"] = True
        return result

    document = result.get("document")
    if not isinstance(document, dict):
        result["legacy_metadata"] = True
        result["source_sha256"] = None
        return result

    stored_filename = document.get("stored_filename")
    stored_path = document.get("stored_path")
    candidate: Path | None = None

    if isinstance(stored_path, str) and stored_path:
        try:
            exact_path = Path(stored_path)
            if exact_path.is_file():
                candidate = exact_path
        except (OSError, ValueError):
            candidate = None

    if candidate is None and isinstance(stored_filename, str) and stored_filename:
        exact_upload = uploads_directory / Path(stored_filename).name
        if exact_upload.is_file():
            candidate = exact_upload

    if candidate is not None:
        try:
            result["source_sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            result["legacy_metadata"] = False
        except OSError:
            result["source_sha256"] = None
            result["legacy_metadata"] = True
    else:
        result["source_sha256"] = None
        result["legacy_metadata"] = True

    if result_path.is_file():
        try:
            temporary = result_path.with_suffix(result_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(result_path)
        except OSError:
            pass
    return result
