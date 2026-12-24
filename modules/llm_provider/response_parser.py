"""JSON extraction, schema validation, normalization, and secret redaction."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"gsk_[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
]


def redact_secrets(text: str, extra_secrets: Iterable[str | None] = ()) -> str:
    """Remove likely API keys and authorization tokens from logs/errors."""
    if not text:
        return ""
    cleaned = str(text)
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating markdown code fences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Model returned an empty response.")

    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Model JSON root must be an object.")
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Fenced JSON root must be an object.")

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse a valid JSON object from model response.")


def validate_required_keys(
    payload: dict[str, Any],
    required_keys: Iterable[str],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure required keys exist; apply explicit defaults for optional missing fields."""
    normalized = dict(payload)
    if defaults:
        for key, value in defaults.items():
            normalized.setdefault(key, value)
    missing = [key for key in required_keys if key not in normalized]
    if missing:
        raise ValueError(f"Missing required JSON fields: {', '.join(missing)}")
    return normalized


def is_daily_quota_message(detail: str) -> bool:
    """Detect provider messages indicating daily/hard quota exhaustion."""
    lowered = (detail or "").lower()
    markers = (
        "per day",
        "daily",
        "rpd",
        "tpd",
        "quota exceeded",
        "insufficient_quota",
        "exceeded your current quota",
        "free-models-per-day",
        "rate limit exceeded for today",
        "resource_exhausted",
    )
    return any(marker in lowered for marker in markers)


def parse_retry_after(headers: Any) -> float:
    """Safely parse HTTP Retry-After header (seconds only; ignores HTTP dates)."""
    if headers is None:
        return 0.0
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return 0.0
    try:
        return max(0.0, min(300.0, float(str(value).strip())))
    except (TypeError, ValueError):
        return 0.0
