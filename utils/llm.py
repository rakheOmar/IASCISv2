"""LLM Manager - unified interface for multiple LLM providers via LiteLLM."""

import os
import re
import time
from itertools import cycle
from typing import Any

from litellm import completion

from utils.logger import get_logger

logger = get_logger(__name__)


class LLMManager:
    """Unified LLM interface with key rotation and retry logic."""

    def __init__(self, model: str = "groq/llama-3.3-70b-versatile"):
        self.model = model
        self.key_pool = self._load_keys()

    def _load_keys(self) -> cycle | None:
        """Load API keys from env. Supports KEY and KEY_1..KEY_15 patterns."""
        provider = self.model.split("/")[0].upper()
        env_prefix = f"{provider}_API_KEY"

        keys = [v for i in range(1, 16) if (v := os.getenv(f"{env_prefix}_{i}"))]
        if not keys and (single := os.getenv(env_prefix)):
            keys = [single]

        if not keys:
            logger.warning(f"No API keys found for {provider}")
            return None

        logger.info(f"Loaded {len(keys)} {provider} key(s) for {self.model}")
        return cycle(keys)

    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: dict | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        max_retries: int = 3,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate completion with automatic key rotation and retries."""
        if not self.key_pool:
            return {"content": None, "error": f"No API keys for {self.model}"}

        last_error = None
        start = time.perf_counter()

        for attempt in range(max_retries):
            try:
                params = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "api_key": next(self.key_pool),
                    **({"response_format": response_format} if response_format else {}),
                    **kwargs,
                }
                content = completion(**params).choices[0].message.content
                logger.info(
                    f"LLM response in {(time.perf_counter() - start) * 1000:.0f}ms"
                )
                return {"content": content}

            except Exception as e:
                last_error = str(e)
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries} failed: {last_error}"
                )

                if any(x in last_error for x in ["429", "rate_limit", "quota"]):
                    time.sleep(2**attempt)
                elif "json_validate_failed" in last_error:
                    time.sleep(0.5)
                else:
                    break  # non-retryable

        logger.error(f"LLM call failed: {last_error}")
        return {"content": None, "error": last_error}

    def generate_json(self, messages: list[dict[str, str]], **kwargs) -> dict[str, Any]:
        """Generate JSON response, with raw-extraction fallback."""
        result = self.generate(
            messages, response_format={"type": "json_object"}, **kwargs
        )

        if result.get("error") and "json_validate_failed" in str(result["error"]):
            logger.warning("JSON mode failed, retrying without format constraint")
            result = self.generate(messages, **kwargs)
            if result.get("content") and (
                match := re.search(r"\{[\s\S]*\}", result["content"])
            ):
                result["content"] = match.group(0)

        return result

    def generate_text(
        self, prompt: str, system: str | None = None, **kwargs
    ) -> dict[str, Any]:
        """Generate from a simple text prompt."""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return self.generate(msgs, **kwargs)


_cache: dict[str, LLMManager] = {}


def get_llm(model: str = "groq/llama-3.3-70b-versatile") -> LLMManager:
    """Get or create a cached LLMManager for the given model."""
    if model not in _cache:
        _cache[model] = LLMManager(model)
    return _cache[model]
