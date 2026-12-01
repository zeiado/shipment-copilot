"""Claude through the official Anthropic Python SDK (anthropic 2.x, Messages API).

Structured output uses `parse(output_format=PydanticModel)`: the SDK turns the model into a
JSON schema for `output_config.format`, and the response is constrained to it.

Requests go through `with_raw_response` so the stop reason and usage are read from the raw
JSON *before* the SDK validates the output. Otherwise a response cut off at max_tokens would
fail inside the SDK as a bare pydantic error, and its (billed) usage would never be recorded.
The raw helper with `parse` exists on the beta Messages endpoint, which accepts every model,
so all requests use it; the refusal-fallback beta is only added for models that support it.

On Claude Opus 5.5 / Sonnet 5.5 the request opts into server-side refusal fallbacks
(beta `server-side-fallback-2026-07-01`, `fallbacks="default"`): if the model declines on a
safety classifier, the API re-runs the request on a suitable fallback model within the same
call. Haiku has no server-side fallback. Temperature is not sent: current Claude models
reject sampling parameters.
"""

import time
from dataclasses import replace

import anthropic
from pydantic import BaseModel, ValidationError

from app.llm.base import (
    LLMResponse,
    Message,
    RefusalError,
    StructuredOutputError,
    TruncatedOutputError,
)
from app.llm.pricing import PRICES_PER_MTOK, cost_usd

FALLBACK_BETA = "server-side-fallback-2026-07-01"
MODELS_WITH_SERVER_FALLBACK = {"claude-opus-5-5", "claude-sonnet-5-5"}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, *, http_client=None) -> None:
        self.model = model
        self._client = anthropic.Anthropic(
            api_key=api_key, max_retries=2, timeout=120.0, http_client=http_client
        )

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        params: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self.model in MODELS_WITH_SERVER_FALLBACK:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"

        raw_api = self._client.beta.messages.with_raw_response
        start = time.perf_counter()
        if response_model is not None:
            raw = raw_api.parse(output_format=response_model, **params)
        else:
            raw = raw_api.create(**params)
        latency_ms = (time.perf_counter() - start) * 1000
        data = raw.http_response.json()

        # After a fallback, `model` names the model that actually answered; bill at its
        # price when we know it, otherwise at the requested model's price.
        served_by = data["model"] if ("anthropic", data["model"]) in PRICES_PER_MTOK else self.model
        usage = data["usage"]
        result = LLMResponse(
            text="".join(b["text"] for b in data["content"] if b["type"] == "text"),
            parsed=None,
            provider=self.name,
            model=served_by,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cost_usd=cost_usd(self.name, served_by, usage["input_tokens"], usage["output_tokens"]),
            latency_ms=latency_ms,
            metadata=dict(metadata or {}),
        )
        # Check stop_reason before using content: a refusal or truncation is billed, but its
        # content is not a usable answer.
        if data["stop_reason"] == "refusal":
            category = (data.get("stop_details") or {}).get("category")
            raise RefusalError(f"{data['model']} refused (category={category})", result)
        if data["stop_reason"] == "max_tokens":
            raise TruncatedOutputError(f"{data['model']} hit max_tokens={max_tokens}", result)
        if response_model is None:
            return result
        try:
            parsed = raw.parse().parsed_output
        except ValidationError as exc:
            raise StructuredOutputError(f"{self.model}: {exc}", result) from exc
        return replace(result, parsed=parsed)
