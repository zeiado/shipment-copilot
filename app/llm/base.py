"""The one interface every model provider implements.

The agent never calls an SDK directly. It calls `provider.generate(...)` and gets back an
LLMResponse with the same fields whichever model ran, which is what lets the eval swap models
by config and compare cost and latency on equal terms.

Structured output, not native tool calling: when the agent needs a decision (an intent, tool
arguments, a cited answer) it passes a Pydantic model as `response_model`, and each provider
uses its own JSON-schema output feature to fill it. The code then decides which tool runs. That
works the same on every provider, keeps the tool allowlist in code rather than in the model's
hands, and small local models are far more reliable at filling a schema than at tool calling.
"""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str  # raw text; for structured calls, the JSON the model produced
    parsed: BaseModel | None  # validated `response_model` instance, None for text calls
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    metadata: dict = field(default_factory=dict)  # e.g. the prompt ID, for usage records


class LLMError(Exception):
    """Base class for provider failures the caller may want to handle.

    `usage` is set when the provider did run and bill the call (a truncated or refused answer
    still costs tokens), so the spend tracker can record it before the error propagates.
    """

    def __init__(self, message: str, usage: "LLMResponse | None" = None) -> None:
        super().__init__(message)
        self.usage = usage


class StructuredOutputError(LLMError):
    """The model's output did not validate against `response_model`."""


class TruncatedOutputError(LLMError):
    """Generation stopped at max_tokens, so the output is incomplete."""


class RefusalError(LLMError):
    """The provider declined to answer (for example, a safety refusal)."""


class SpendCapExceeded(LLMError):
    """A paid call would take this month's spend over PAID_SPEND_CAP_USD."""


class LLMProvider(Protocol):
    name: str  # "ollama", "anthropic", "openai"
    model: str

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse: ...
