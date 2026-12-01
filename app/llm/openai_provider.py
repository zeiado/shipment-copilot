"""OpenAI models through the official SDK (openai 3.x, Responses API).

Structured output uses `responses.parse(text_format=PydanticModel)`, which constrains the
output to the model's JSON schema. As in the Anthropic provider, requests go through
`with_raw_response` so status and usage are read before the SDK validates the output: a
truncated response must raise TruncatedOutputError with its billed usage, not a bare pydantic
error. Temperature is not sent: OpenAI's reasoning models reject it.
"""

import time
from dataclasses import replace

import openai
from pydantic import BaseModel, ValidationError

from app.llm.base import (
    LLMResponse,
    Message,
    RefusalError,
    StructuredOutputError,
    TruncatedOutputError,
)
from app.llm.pricing import cost_usd


def _output_text(data: dict) -> str:
    return "".join(
        part.get("text", "")
        for item in data.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


def _has_refusal(data: dict) -> bool:
    return any(
        part.get("type") == "refusal"
        for item in data.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
    )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, *, http_client=None) -> None:
        self.model = model
        self._client = openai.OpenAI(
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
            "instructions": system,
            "input": [{"role": m.role, "content": m.content} for m in messages],
            "max_output_tokens": max_tokens,
            "store": False,  # don't keep conversation state on OpenAI's side
        }
        raw_api = self._client.responses.with_raw_response
        start = time.perf_counter()
        if response_model is not None:
            raw = raw_api.parse(text_format=response_model, **params)
        else:
            raw = raw_api.create(**params)
        latency_ms = (time.perf_counter() - start) * 1000
        data = raw.http_response.json()

        usage = data["usage"]
        result = LLMResponse(
            text=_output_text(data),
            parsed=None,
            provider=self.name,
            model=self.model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cost_usd=cost_usd(self.name, self.model, usage["input_tokens"], usage["output_tokens"]),
            latency_ms=latency_ms,
            metadata=dict(metadata or {}),
        )
        if data.get("status") == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason")
            raise TruncatedOutputError(f"{self.model} incomplete (reason={reason})", result)
        if _has_refusal(data):
            raise RefusalError(f"{self.model} refused", result)
        if response_model is None:
            return result
        try:
            parsed = raw.parse().output_parsed
        except ValidationError as exc:
            raise StructuredOutputError(f"{self.model}: {exc}", result) from exc
        if parsed is None:
            raise StructuredOutputError(f"{self.model}: no parsed output", result)
        return replace(result, parsed=parsed)
