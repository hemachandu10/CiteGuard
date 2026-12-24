"""Google AI Studio (Gemini REST API) adapter."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from modules.llm_provider.model_config import ProviderConfig
from modules.llm_provider.providers.openai_compat import ProviderCallError
from modules.llm_provider.response_parser import (
    is_daily_quota_message,
    parse_json_object,
    parse_retry_after,
    redact_secrets,
)


class GoogleAIStudioAdapter:
    """Zero-extra-dependency REST adapter for Google AI Studio Gemini models."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.provider = config.provider
        self.model = config.model

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if not self.config.api_key:
            raise ProviderCallError(
                "No Google AI Studio API key configured. Set GOOGLE_API_KEY or GEMINI_API_KEY.",
                provider=self.provider,
                model=self.model,
                error_class="missing_credentials",
                retryable=False,
                fallback_eligible=True,
            )

        base = self.config.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        model_id = urllib.parse.quote(self.config.model, safe="")
        url = f"{base}/models/{model_id}:generateContent?key={urllib.parse.quote(self.config.api_key, safe='')}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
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
                    f"google HTTP 429 {'daily quota exhausted' if daily else 'rate limited'}: {detail}",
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
                    f"google HTTP {code} auth/access error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="auth_error",
                    status_code=code,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if code == 404:
                raise ProviderCallError(
                    f"google HTTP 404 model not found: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_model",
                    status_code=404,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if code == 400:
                raise ProviderCallError(
                    f"google HTTP 400 invalid request: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_request",
                    status_code=400,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if 500 <= code < 600:
                raise ProviderCallError(
                    f"google HTTP {code} server error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="server_error",
                    status_code=code,
                    retry_after=retry_after,
                    retryable=True,
                    fallback_eligible=True,
                ) from error
            raise ProviderCallError(
                f"google HTTP {code}: {detail}",
                provider=self.provider,
                model=self.model,
                error_class="http_error",
                status_code=code,
                retryable=False,
                fallback_eligible=True,
            ) from error
        except TimeoutError as error:
            raise ProviderCallError(
                f"google request timed out after {self.config.timeout_seconds}s.",
                provider=self.provider,
                model=self.model,
                error_class="timeout",
                retryable=True,
                fallback_eligible=True,
            ) from error
        except urllib.error.URLError as error:
            raise ProviderCallError(
                f"google connection error: {redact_secrets(str(error.reason), [self.config.api_key])}",
                provider=self.provider,
                model=self.model,
                error_class="connection_error",
                retryable=True,
                fallback_eligible=True,
            ) from error
        except json.JSONDecodeError as error:
            raise ProviderCallError(
                "google returned invalid JSON envelope.",
                provider=self.provider,
                model=self.model,
                error_class="malformed_response",
                retryable=False,
                fallback_eligible=True,
            ) from error

        try:
            candidates = body["candidates"]
            text = candidates[0]["content"]["parts"][0]["text"]
            return parse_json_object(text)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ProviderCallError(
                f"google response did not contain valid JSON: {error}",
                provider=self.provider,
                model=self.model,
                error_class="malformed_response",
                retryable=False,
                fallback_eligible=True,
            ) from error
