"""Collision-safe local storage for uploaded PDFs and processed JSON."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any


def _safe_stem(filename: str) -> str:
    """Return a short filesystem-safe stem without trusting the uploaded path."""
    stem = Path(Path(filename).name).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (safe_stem or "manuscript")[:100]


def _unique_path(directory: Path, filename: str, suffix: str) -> Path:
    """Create an exclusive path so existing local documents are never overwritten."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(filename)
    for _ in range(10):
        candidate = directory / f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"
        try:
            candidate.open("xb").close()
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError("Could not allocate a unique local filename.")


def save_uploaded_pdf(pdf_bytes: bytes, filename: str, directory: Path) -> Path:
    """Save validated manuscript bytes locally without overwriting an existing file."""
    destination = _unique_path(directory, filename, ".pdf")
    destination.write_bytes(pdf_bytes)
    return destination


def save_processed_json(
    result: dict[str, Any], filename: str, directory: Path
) -> Path:
    """Write a processed result as UTF-8 JSON using a unique output filename."""
    destination = _unique_path(directory, filename, ".json")
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return destination
