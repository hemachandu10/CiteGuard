"""Provider quota, cooldown, and usage tracking (never stores secrets)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProviderQuotaState:
    provider: str
    model: str
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    daily_quota_exhausted: bool = False
    requests_sent: int = 0
    requests_succeeded: int = 0
    requests_failed: int = 0
    rate_limit_hits: int = 0
    last_error_class: str = ""
    last_error_message: str = ""
    last_updated: float = field(default_factory=time.time)

    def is_available(self, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        return t >= self.cooldown_until

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "cooldown_until": self.cooldown_until,
            "cooldown_reason": self.cooldown_reason,
            "daily_quota_exhausted": self.daily_quota_exhausted,
            "requests_sent": self.requests_sent,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "rate_limit_hits": self.rate_limit_hits,
            "last_error_class": self.last_error_class,
            "last_error_message": self.last_error_message,
            "last_updated": self.last_updated,
        }


class QuotaManager:
    """Tracks per-provider request counts and cooldown windows."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.state_path = state_path
        self._states: dict[str, ProviderQuotaState] = {}
        if state_path and state_path.is_file():
            self._load()

    @staticmethod
    def _key(provider: str, model: str) -> str:
        return f"{provider.strip().lower()}::{model.strip().lower()}"

    def _state(self, provider: str, model: str) -> ProviderQuotaState:
        key = self._key(provider, model)
        if key not in self._states:
            self._states[key] = ProviderQuotaState(provider=provider, model=model)
        return self._states[key]

    def is_available(self, provider: str, model: str, now: float | None = None) -> bool:
        return self._state(provider, model).is_available(now=now)

    def record_attempt(self, provider: str, model: str) -> None:
        s = self._state(provider, model)
        s.requests_sent += 1
        s.last_updated = time.time()

    def record_success(self, provider: str, model: str) -> None:
        s = self._state(provider, model)
        s.requests_succeeded += 1
        s.cooldown_until = 0.0
        s.cooldown_reason = ""
        s.daily_quota_exhausted = False
        s.last_updated = time.time()
        self._persist()

    def record_failure(
        self,
        provider: str,
        model: str,
        *,
        error_class: str,
        reason: str,
        cooldown_seconds: float = 0.0,
        daily_quota: bool = False,
        rate_limit: bool = False,
    ) -> None:
        s = self._state(provider, model)
        s.requests_failed += 1
        s.last_error_class = error_class
        s.last_error_message = reason[:300]
        if rate_limit:
            s.rate_limit_hits += 1
        if daily_quota:
            s.daily_quota_exhausted = True
            cooldown_seconds = max(cooldown_seconds, 3600.0)
        if cooldown_seconds > 0:
            s.cooldown_until = max(s.cooldown_until, time.time() + cooldown_seconds)
            s.cooldown_reason = reason[:200]
        s.last_updated = time.time()
        self._persist()

    def reset_cooldown(self, provider: str, model: str) -> None:
        s = self._state(provider, model)
        s.cooldown_until = 0.0
        s.cooldown_reason = ""
        s.daily_quota_exhausted = False
        s.last_updated = time.time()
        self._persist()

    def summary(self) -> list[dict[str, Any]]:
        now = time.time()
        rows = []
        for s in self._states.values():
            d = s.to_dict()
            d["available_now"] = s.is_available(now)
            d["cooldown_remaining_seconds"] = max(0.0, round(s.cooldown_until - now, 1))
            rows.append(d)
        return rows

    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
            if not isinstance(raw, dict):
                return
            for key, item in raw.items():
                if not isinstance(item, dict):
                    continue
                self._states[key] = ProviderQuotaState(
                    provider=str(item.get("provider", "")),
                    model=str(item.get("model", "")),
                    cooldown_until=float(item.get("cooldown_until", 0.0) or 0.0),
                    cooldown_reason=str(item.get("cooldown_reason", "")),
                    daily_quota_exhausted=bool(item.get("daily_quota_exhausted", False)),
                    requests_sent=int(item.get("requests_sent", 0) or 0),
                    requests_succeeded=int(item.get("requests_succeeded", 0) or 0),
                    requests_failed=int(item.get("requests_failed", 0) or 0),
                    rate_limit_hits=int(item.get("rate_limit_hits", 0) or 0),
                    last_error_class=str(item.get("last_error_class", "")),
                    last_error_message=str(item.get("last_error_message", "")),
                    last_updated=float(item.get("last_updated", 0.0) or 0.0),
                )
        except (OSError, ValueError, json.JSONDecodeError):
            return

    def _persist(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            payload = {k: v.to_dict() for k, v in self._states.items()}
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)
        except OSError:
            pass
