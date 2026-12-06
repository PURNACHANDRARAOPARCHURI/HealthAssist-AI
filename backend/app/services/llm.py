"""Gemini gateway with tiered routing, retries, a circuit breaker and model fallback.

Routing policy (cost/latency vs. quality):
  * fast tier   (gemini-2.5-flash, thinking off): routing, extraction, judging, simple Q&A
  * strong tier (gemini-2.5-pro, bounded thinking): multimodal or complex clinical reasoning
If the strong tier fails or its breaker is open, the request degrades to the fast tier instead
of erroring.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.core.config import settings
from app.core.logging import log
from app.core.resilience import CircuitBreaker, CircuitOpenError

M = TypeVar("M", bound=BaseModel)


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, errors.ServerError | TimeoutError):
        return True
    return isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429


class LLMGateway:
    def __init__(self) -> None:
        if settings.gemini_use_vertex:
            self.client = genai.Client(vertexai=True, project=settings.gcp_project, location=settings.gcp_location)
        else:
            self.client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        self.breakers = {
            settings.llm_fast_model: CircuitBreaker("llm-fast"),
            settings.llm_strong_model: CircuitBreaker("llm-strong"),
        }
        self._bg_lock = asyncio.Lock()
        self._bg_next = 0.0

    async def _pace_background(self) -> None:
        """Space out background calls so interactive questions keep most of a small per-minute quota."""
        async with self._bg_lock:
            delay = self._bg_next - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._bg_next = time.monotonic() + settings.llm_background_min_interval_s

    def _models(self, strong: bool) -> list[str]:
        return [settings.llm_strong_model, settings.llm_fast_model] if strong else [settings.llm_fast_model]

    def _config(self, model: str, system: str | None, schema: type[BaseModel] | None,
                temperature: float, max_tokens: int | None) -> types.GenerateContentConfig:
        budget = (settings.llm_strong_thinking_budget if model == settings.llm_strong_model
                  else settings.llm_fast_thinking_budget)
        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": temperature,
            "max_output_tokens": max_tokens or settings.llm_max_output_tokens,
        }
        if budget >= 0:  # negative: send no thinking config (Flash-Lite models reject one)
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        if schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = schema
        return types.GenerateContentConfig(**kwargs)

    async def generate(self, contents: Any, *, system: str | None = None, schema: type[M] | None = None,
                       strong: bool = False, temperature: float = 0.1,
                       max_tokens: int | None = None, background: bool = False) -> tuple[str | M, str]:
        """Return (text or parsed schema object, model used). `background` marks work nobody is
        waiting on (extraction, image description), which is paced when LLM_BACKGROUND_MIN_INTERVAL_S > 0."""
        if background and settings.llm_background_min_interval_s > 0:
            await self._pace_background()
        last_exc: Exception | None = None
        for model in self._models(strong):
            cfg = self._config(model, system, schema, temperature, max_tokens)
            try:
                async for attempt in AsyncRetrying(stop=stop_after_attempt(3), reraise=True,
                                                   wait=wait_exponential_jitter(0.3, 4),
                                                   retry=retry_if_exception(_transient)):
                    with attempt:
                        resp = await self.breakers[model].call(
                            lambda m=model, c=cfg: self.client.aio.models.generate_content(
                                model=m, contents=contents, config=c),
                            timeout_s=settings.llm_timeout_s,
                        )
                if schema is not None:
                    parsed = resp.parsed if isinstance(resp.parsed, schema) else schema.model_validate_json(resp.text)
                    return parsed, model
                return resp.text or "", model
            except (CircuitOpenError, errors.APIError, TimeoutError) as exc:
                last_exc = exc
                log.warning("llm.fallback", model=model, error=str(exc))
        raise RuntimeError("all LLM tiers failed") from last_exc

    async def stream(self, contents: Any, *, system: str | None = None, strong: bool = False,
                     temperature: float = 0.2) -> AsyncIterator[tuple[str, str]]:
        """Yield (token_text, model). Falls back to the next tier only if no token was emitted yet."""
        last_exc: Exception | None = None
        for model in self._models(strong):
            breaker = self.breakers[model]
            if breaker.state == "open":
                continue
            emitted = False
            try:
                cfg = self._config(model, system, None, temperature, None)
                stream = await self.client.aio.models.generate_content_stream(
                    model=model, contents=contents, config=cfg)
                async for chunk in stream:
                    if chunk.text:
                        emitted = True
                        yield chunk.text, model
                return
            except Exception as exc:
                last_exc = exc
                log.warning("llm.stream_fallback", model=model, error=str(exc))
                if emitted:
                    raise
        raise RuntimeError("all LLM tiers failed") from last_exc


_gateway: LLMGateway | None = None


def llm() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
