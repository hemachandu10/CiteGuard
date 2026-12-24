"""Generic OpenAI-compatible HTTP chat-completions adapter."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from modules.llm_provider.model_config import ProviderConfig
from modules.llm_provider.response_parser import (
    is_daily_quota_message,
    parse_json_object,
    parse_retry_after,
    redact_secrets,
)


class ProviderCallError(RuntimeError):
    """Classified error emitted by a single provider adapter."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        error_class: str,
        status_code: int | None = None,
        retry_after: float = 0.0,
        retryable: bool = False,
        fallback_eligible: bool = True,
        daily_quota: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.error_class = error_class
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.daily_quota = daily_quota


class OpenAICompatAdapter:
    """Minimal stdlib HTTP adapter for OpenAI-compatible /chat/completions APIs."""

    extra_headers: dict[str, str] = {}

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.provider = config.provider
        self.model = config.model

    def _build_payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if not self.config.api_key:
            raise ProviderCallError(
                f"No API key configured for provider '{self.provider}'.",
                provider=self.provider,
                model=self.model,
                error_class="missing_credentials",
                retryable=False,
                fallback_eligible=True,
            )

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = self._build_payload(system_prompt, user_prompt)
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.config.timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raw_detail = ""
            try:
                raw_detail = error.read().decode("utf-8", errors="replace")
            except Exception:
                raw_detail = str(error)
            detail = redact_secrets(raw_detail, [self.config.api_key])[:400]
            retry_after = parse_retry_after(error.headers)
            code = error.code
            if code == 429:
                daily = is_daily_quota_message(detail)
                raise ProviderCallError(
                    f"{self.provider} HTTP 429 {'daily quota exhausted' if daily else 'rate limited'}: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="daily_quota_exhausted" if daily else "rate_limit",
                    status_code=429,
                    retry_after=retry_after,
                    retryable=not daily,
                    fallback_eligible=True,
                    daily_quota=daily,
                ) from error
            if code in (401, 403):
                raise ProviderCallError(
                    f"{self.provider} HTTP {code} auth/access error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="auth_error",
                    status_code=code,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if code == 404:
                raise ProviderCallError(
                    f"{self.provider} HTTP 404 model/endpoint not found: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_model",
                    status_code=404,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if code == 400:
                raise ProviderCallError(
                    f"{self.provider} HTTP 400 invalid request: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_request",
                    status_code=400,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if 500 <= code < 600:
                raise ProviderCallError(
                    f"{self.provider} HTTP {code} temporary server error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="server_error",
                    status_code=code,
                    retry_after=retry_after,
                    retryable=True,
                    fallback_eligible=True,
                ) from error
            raise ProviderCallError(
                f"{self.provider} HTTP {code}: {detail}",
                provider=self.provider,
                model=self.model,
                error_class="http_error",
                status_code=code,
                retryable=False,
                fallback_eligible=True,
            ) from error
        except TimeoutError as error:
            raise ProviderCallError(
                f"{self.provider} request timed out after {self.config.timeout_seconds}s.",
                provider=self.provider,
                model=self.model,
                error_class="timeout",
                retryable=True,
                fallback_eligible=True,
            ) from error
        except urllib.error.URLError as error:
            raise ProviderCallError(
                f"{self.provider} connection error: {redact_secrets(str(error.reason), [self.config.api_key])}",
                provider=self.provider,
                model=self.model,
                error_class="connection_error",
                retryable=True,
                fallback_eligible=True,
            ) from error
        except json.JSONDecodeError as error:
            raise ProviderCallError(
                f"{self.provider} returned invalid JSON envelope.",
                provider=self.provider,
                model=self.model,
                error_class="malformed_response",
                retryable=False,
                fallback_eligible=True,
            ) from error

        try:
            content = body["choices"][0]["message"]["content"]
            return parse_json_object(content)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ProviderCallError(
                f"{self.provider} response did not contain a valid JSON object: {error}",
                provider=self.provider,
                model=self.model,
                error_class="malformed_response",
                retryable=False,
                fallback_eligible=True,
            ) from error
