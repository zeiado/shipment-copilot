"""Wrap any provider so each call becomes a Langfuse "generation": model, masked input and
output, token counts, cost and latency, plus the prompt ID that produced it."""

from pydantic import BaseModel

from app.llm.base import LLMError, LLMProvider, LLMResponse, Message
from app.tracing import get_tracer


def _record(gen, r: LLMResponse) -> None:
    gen.update(
        model=r.model,
        output=r.text,
        usage_details={"input": r.input_tokens, "output": r.output_tokens},
        cost_details={"total": r.cost_usd},
        metadata={"latency_ms": round(r.latency_ms, 1), "provider": r.provider},
    )


class TracedProvider:
    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.name, self.model = inner.name, inner.model

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        prompt_id = (metadata or {}).get("prompt_id", "unnamed")
        with get_tracer().observation(
            f"llm:{prompt_id.split('+')[0]}",
            as_type="generation",
            model=self.model,
            input={"system": system, "messages": [m.content for m in messages]},
            metadata={"prompt_id": prompt_id, "schema": getattr(response_model, "__name__", None)},
        ) as gen:
            try:
                result = self._inner.generate(
                    system=system,
                    messages=messages,
                    response_model=response_model,
                    max_tokens=max_tokens,
                    metadata=metadata,
                )
            except LLMError as exc:
                if exc.usage is not None:
                    _record(gen, exc.usage)
                gen.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                raise
            _record(gen, result)
            return result
