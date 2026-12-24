"""OpenRouter free-model adapter."""

from __future__ import annotations

from typing import Any

from modules.llm_provider.model_config import ProviderConfig
from modules.llm_provider.providers.openai_compat import OpenAICompatAdapter


class OpenRouterAdapter(OpenAICompatAdapter):
    """Adapter for OpenRouter's OpenAI-compatible API (free models)."""

    extra_headers = {
        "HTTP-Referer": "https://github.com/Pravallika739/CiteGuard",
        "X-Title": "CiteGuard",
    }

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)

    def _build_payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        # Some OpenRouter free models reject max_completion_tokens; use max_tokens.
        return {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
