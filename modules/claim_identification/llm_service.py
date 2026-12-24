"""Configurable structured-JSON LLM service."""

from __future__ import annotations

import json
import os
import hashlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


class LLMUnavailableError(LLMError):
    pass


class InvalidLLMResponseError(LLMError):
    pass


class RateLimitError(LLMUnavailableError):
    pass


class ForbiddenError(LLMUnavailableError):
    pass


class InvalidRequestError(LLMUnavailableError):
    pass


class LLMClient(Protocol):
    provider: str
    model: str

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = 60

    @classmethod
    def from_environment(cls) -> "LLMConfig":
        provider = os.getenv("CITEGUARD_LLM_PROVIDER", "openai").strip().lower()
        if provider in ("", "none", "disabled"):
            provider = "none"
        return cls(
            provider=provider,
            model=os.getenv("CITEGUARD_LLM_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("CITEGUARD_LLM_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv(
                "CITEGUARD_LLM_BASE_URL", "https://api.openai.com/v1"
            ).rstrip("/"),
            timeout_seconds=int(os.getenv("CITEGUARD_LLM_TIMEOUT_SECONDS", "60")),
        )


class OpenAICompatibleClient:
    """Minimal OpenAI chat-completions client without external SDK dependencies."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.provider = config.provider
        self.model = config.model
        self._batch_cache: dict[str, dict[str, Any]] = {}
        self.cache_hits = 0
        self.recovered_temporary_errors = 0
        self.recovered_temporary_errors = 0

    @staticmethod
    def _retry_after_seconds(error: urllib.error.HTTPError) -> float:
        value = error.headers.get("retry-after") or error.headers.get("Retry-After")
        if not value:
            return 0.0
        try:
            return max(0.0, float(value))
        except ValueError:
            return 0.0

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.config.provider == "none":
            raise LLMUnavailableError(
                "LLM processing is disabled. Configure CITEGUARD_LLM_PROVIDER "
                "and a provider API key to enable Stage 3A."
            )
        if not self.config.api_key:
            raise LLMUnavailableError(
                "No LLM API key is configured. Set CITEGUARD_LLM_API_KEY "
                "or OPENAI_API_KEY."
            )

        payload = {
            "model": self.config.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 4096,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "provider": self.config.provider,
                    "model": self.config.model,
                    "system": system_prompt,
                    "user": user_prompt,
                    "payload": payload,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        if cache_key in self._batch_cache:
            self.cache_hits += 1
            return json.loads(json.dumps(self._batch_cache[cache_key]))

        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        max_attempts = 4
        recovered_for_request = False
        for attempt in range(max_attempts):
            request = urllib.request.Request(
                f"{self.config.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.config.timeout_seconds
                ) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                if error.code == 429:
                    if attempt + 1 >= max_attempts:
                        raise RateLimitError(
                            "LLM HTTP 429 rate/quota limit reached after "
                            f"{max_attempts} bounded attempts: {detail}"
                        ) from error
                    retry_after = self._retry_after_seconds(error)
                    delay = retry_after if retry_after > 0 else 2 ** attempt
                    delay = min(delay, 60.0)
                    recovered_for_request = True
                    time.sleep(delay)
                    continue
                raise LLMUnavailableError(
                    f"LLM provider returned HTTP {error.code}: {detail}"
                ) from error
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                raise LLMUnavailableError(
                    f"LLM provider request failed: {error}"
                ) from error

        if recovered_for_request:
            self.recovered_temporary_errors += 1

        try:
            content = response_payload["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise InvalidLLMResponseError(
                    "The LLM response JSON root must be an object."
                )
            self._batch_cache[cache_key] = parsed
            return json.loads(json.dumps(parsed))
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise InvalidLLMResponseError(
                "The LLM response did not contain valid structured JSON."
            ) from error


class GroqSDKClient:
    """Groq official-SDK adapter for Groq hosts, preserving the LLMClient protocol."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.provider = config.provider
        self.model = config.model
        self._batch_cache: dict[str, dict[str, Any]] = {}
        self.cache_hits = 0
        self.recovered_temporary_errors = 0
        if not config.api_key:
            raise LLMUnavailableError(
                "No Groq API key is configured. Set CITEGUARD_LLM_API_KEY "
                "or GROQ_API_KEY."
            )

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        try:
            from groq import Groq
        except ImportError as error:
            raise LLMUnavailableError(
                "The official groq package is not installed. Install requirements.txt."
            ) from error

        payload_key = {
            "provider": self.config.provider,
            "model": self.config.model,
            "system": system_prompt,
            "user": user_prompt,
        }
        cache_key = hashlib.sha256(
            json.dumps(payload_key, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if cache_key in self._batch_cache:
            self.cache_hits += 1
            return json.loads(json.dumps(self._batch_cache[cache_key]))

        sdk_base_url = self.config.base_url
        if sdk_base_url.lower().rstrip("/").endswith("/openai/v1"):
            sdk_base_url = sdk_base_url.lower().rstrip("/")[: -len("/openai/v1")]

        client = Groq(
            api_key=self.config.api_key,
            base_url=sdk_base_url,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        max_attempts = 4
        recovered_for_request = False
        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.create(
                    model=self.config.model,
                    temperature=0,
                    max_tokens=4096,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                break
            except Exception as error:
                status_code = getattr(error, "status_code", None)
                sdk_response = getattr(error, "response", None)
                if status_code is None:
                    status_code = getattr(sdk_response, "status_code", None)
                if status_code == 429:
                    if attempt + 1 >= max_attempts:
                        raise RateLimitError(
                            "Groq HTTP 429 free-tier rate/quota limit reached "
                            f"after {max_attempts} bounded attempts."
                        ) from error
                    retry_after = 0.0
                    if sdk_response is not None:
                        raw_ra = getattr(sdk_response, "headers", {}).get("retry-after", "0")
                        try:
                            retry_after = max(0.0, float(raw_ra or 0))
                        except (TypeError, ValueError):
                            retry_after = 0.0
                    delay = retry_after if retry_after > 0 else 2 ** attempt
                    time.sleep(min(delay, 60.0))
                    recovered_for_request = True
                    continue
                if status_code == 403:
                    raise ForbiddenError(
                        "Groq HTTP 403 forbidden: request rejected before completion "
                        "(likely API-key, account, model, region, or network policy)."
                    ) from error
                if status_code == 400:
                    body = getattr(error, "body", None)
                    message = ""
                    error_code = ""
                    error_type = ""
                    if isinstance(body, dict):
                        nested = body.get("error")
                        if isinstance(nested, dict):
                            message = str(nested.get("message", "")).replace("\n", " ")
                            error_code = str(nested.get("code", "")).strip()
                            error_type = str(nested.get("type", "")).strip()
                    api_key = self.config.api_key or ""
                    if api_key:
                        message = message.replace(api_key, "[REDACTED]")
                    detail = "Groq HTTP 400 invalid request"
                    if error_code:
                        detail += f" (code={error_code})"
                    if error_type:
                        detail += f", type={error_type}"
                    if message:
                        detail += f": {message}"
                    raise InvalidRequestError(detail) from error
                if status_code is not None:
                    raise LLMUnavailableError(
                        f"Groq API returned HTTP {status_code}."
                    ) from error
                raise LLMUnavailableError(
                    f"Groq SDK request failed: {type(error).__name__}"
                ) from error

        if recovered_for_request:
            self.recovered_temporary_errors += 1

        try:
            content = response.choices[0].message.content
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise InvalidLLMResponseError(
                    "The Groq response JSON root must be an object."
                )
            self._batch_cache[cache_key] = parsed
            return json.loads(json.dumps(parsed))
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, AttributeError) as error:
            raise InvalidLLMResponseError(
                "The Groq response did not contain valid structured JSON."
            ) from error


def create_llm_client(config: LLMConfig) -> LLMClient:
    """Choose an SDK/HTTP adapter without changing claim-processing logic."""
    if (
        "groq.com" in config.base_url.lower()
        or config.provider.lower() == "groq"
    ):
        return GroqSDKClient(config)
    return OpenAICompatibleClient(config)
