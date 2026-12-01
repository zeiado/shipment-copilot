"""Build the provider for a request from config: which provider, which model, which mode.

live:    Metered(real provider)
record:  Recording(Metered(real provider))   -> also appends to the cassette
replay:  Replay(cassette)                    -> never touches a model or the spend cap
"""

from pathlib import Path

import psycopg
from pydantic import SecretStr

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMError, LLMProvider
from app.llm.metering import MeteredProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.pricing import price_per_mtok
from app.llm.replay import RecordingProvider, ReplayProvider
from app.llm.traced import TracedProvider

ROOT = Path(__file__).resolve().parent.parent.parent


class ProviderConfigError(LLMError):
    pass


def default_model(settings: Settings, provider: str) -> str:
    return {
        "ollama": settings.ollama_chat_model,
        "anthropic": settings.anthropic_model,
        "openai": settings.openai_model,
    }[provider]


def _key(secret: SecretStr | None, env_name: str) -> str:
    # `ANTHROPIC_API_KEY=` in .env arrives as an empty secret, not None: treat both as unset.
    value = secret.get_secret_value() if secret else ""
    if not value:
        raise ProviderConfigError(f"{env_name} is not set")
    return value


def _live(settings: Settings, provider: str, model: str) -> LLMProvider:
    if provider == "ollama":
        return OllamaProvider(settings.ollama_base_url, model)
    # Fail at construction, before any request, if a paid model has no price: the spend cap
    # cannot work without one.
    price_per_mtok(provider, model)
    if provider == "anthropic":
        return AnthropicProvider(_key(settings.anthropic_api_key, "ANTHROPIC_API_KEY"), model)
    if provider == "openai":
        return OpenAIProvider(_key(settings.openai_api_key, "OPENAI_API_KEY"), model)
    raise ProviderConfigError(f"unknown provider {provider!r}")


def build_provider(
    settings: Settings,
    conn: psycopg.Connection,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """Tracing is the outermost layer, so a trace shows every call, including replayed ones."""
    provider = provider or settings.default_provider
    model = model or default_model(settings, provider)
    cassette = ROOT / settings.llm_cassette
    if settings.llm_mode == "replay":
        return TracedProvider(ReplayProvider(provider, model, cassette))
    metered = MeteredProvider(_live(settings, provider, model), conn, settings.paid_spend_cap_usd)
    if settings.llm_mode == "record":
        return TracedProvider(RecordingProvider(metered, cassette))
    return TracedProvider(metered)
