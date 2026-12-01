"""Local models through Ollama's POST /api/chat (non-streaming)."""

import time
from dataclasses import replace

import httpx2
from pydantic import BaseModel, ValidationError

from app.llm.base import LLMResponse, Message, StructuredOutputError, TruncatedOutputError


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        num_ctx: int = 8192,
        timeout: float = 300.0,
        transport: httpx2.BaseTransport | None = None,  # tests inject a MockTransport
    ) -> None:
        self.model = model
        # Ollama's default context window is small (a few thousand tokens), and a longer
        # prompt is cut silently: the model would answer without part of the retrieved
        # context. Setting num_ctx explicitly makes room for the system prompt + 5 chunks.
        self._num_ctx = num_ctx
        self._client = httpx2.Client(base_url=base_url, timeout=timeout, transport=transport)

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        body: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            # temperature 0: the same input gives (nearly) the same output, which the eval
            # needs to compare configs fairly.
            "options": {"temperature": 0, "num_ctx": self._num_ctx, "num_predict": max_tokens},
        }
        if response_model is not None:
            # Constrained decoding: Ollama only lets the model emit tokens that keep the
            # output valid against this JSON schema.
            body["format"] = response_model.model_json_schema()

        start = time.perf_counter()
        resp = self._client.post("/api/chat", json=body)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - start) * 1000
        data = resp.json()

        result = LLMResponse(
            text=data["message"]["content"],
            parsed=None,
            provider=self.name,
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            cost_usd=0.0,
            latency_ms=latency_ms,
            metadata=dict(metadata or {}),
        )
        if data.get("done_reason") == "length":
            raise TruncatedOutputError(f"{self.model} hit max_tokens={max_tokens}", result)
        if response_model is None:
            return result
        try:
            parsed = response_model.model_validate_json(result.text)
        except ValidationError as exc:
            # The schema guarantees the shape, not the extra constraints a Pydantic model
            # may add (value ranges, custom validators), so this can still fail.
            raise StructuredOutputError(f"{self.model}: {exc}", result) from exc
        return replace(result, parsed=parsed)
