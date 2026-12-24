"""Groq official-SDK adapter with proper error classification."""

from __future__ import annotations

import json
from typing import Any

from modules.llm_provider.model_config import ProviderConfig
from modules.llm_provider.providers.openai_compat import ProviderCallError
from modules.llm_provider.response_parser import (
    is_daily_quota_message,
    parse_json_object,
    parse_retry_after,
    redact_secrets,
)


class GroqAdapter:
    """Adapter using the official Groq Python SDK (preserves existing working path)."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.provider = config.provider
        self.model = config.model

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if not self.config.api_key:
            raise ProviderCallError(
                "No Groq API key configured. Set GROQ_API_KEY or CITEGUARD_LLM_API_KEY.",
                provider=self.provider,
                model=self.model,
                error_class="missing_credentials",
                retryable=False,
                fallback_eligible=True,
            )
        try:
            from groq import Groq
        except ImportError as error:
            raise ProviderCallError(
                "The official groq package is not installed.",
                provider=self.provider,
                model=self.model,
                error_class="missing_dependency",
                retryable=False,
                fallback_eligible=True,
            ) from error

        sdk_base_url = self.config.base_url.rstrip("/")
        if sdk_base_url.lower().endswith("/openai/v1"):
            sdk_base_url = sdk_base_url[: -len("/openai/v1")]

        client = Groq(
            api_key=self.config.api_key,
            base_url=sdk_base_url,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            sdk_response = getattr(error, "response", None)
            if status_code is None and sdk_response is not None:
                status_code = getattr(sdk_response, "status_code", None)
            headers = getattr(sdk_response, "headers", None) if sdk_response is not None else None
            retry_after = parse_retry_after(headers)
            body = getattr(error, "body", None)
            detail = redact_secrets(
                json.dumps(body) if isinstance(body, dict) else str(error),
                [self.config.api_key],
            )[:400]

            if status_code == 429:
                daily = is_daily_quota_message(detail)
                raise ProviderCallError(
                    f"groq HTTP 429 {'daily quota exhausted' if daily else 'rate limited'}: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="daily_quota_exhausted" if daily else "rate_limit",
                    status_code=429,
                    retry_after=retry_after,
                    retryable=not daily,
                    fallback_eligible=True,
                    daily_quota=daily,
                ) from error
            if status_code in (401, 403):
                raise ProviderCallError(
                    f"groq HTTP {status_code} auth/access error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="auth_error",
                    status_code=status_code,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if status_code == 404:
                raise ProviderCallError(
                    f"groq HTTP 404 model not found: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_model",
                    status_code=404,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if status_code == 400:
                raise ProviderCallError(
                    f"groq HTTP 400 invalid request: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="invalid_request",
                    status_code=400,
                    retryable=False,
                    fallback_eligible=True,
                ) from error
            if status_code is not None and 500 <= status_code < 600:
                raise ProviderCallError(
                    f"groq HTTP {status_code} server error: {detail}",
                    provider=self.provider,
                    model=self.model,
                    error_class="server_error",
                    status_code=status_code,
                    retry_after=retry_after,
                    retryable=True,
                    fallback_eligible=True,
                ) from error
            err_name = type(error).__name__.lower()
            is_timeout = "timeout" in err_name
            is_conn = "connection" in err_name
            raise ProviderCallError(
                f"groq SDK error ({type(error).__name__}): {detail}",
                provider=self.provider,
                model=self.model,
                error_class="timeout" if is_timeout else ("connection_error" if is_conn else "provider_error"),
                retryable=is_timeout or is_conn,
                fallback_eligible=True,
            ) from error

        try:
            content = response.choices[0].message.content
            return parse_json_object(content)
        except (AttributeError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ProviderCallError(
                f"groq returned invalid structured JSON: {error}",
                provider=self.provider,
                model=self.model,
                error_class="malformed_response",
                retryable=False,
                fallback_eligible=True,
            ) from error
