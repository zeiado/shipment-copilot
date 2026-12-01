"""USD per 1M tokens (input, output), standard tier, checked 2026-11-30 against
platform.claude.com and developers.openai.com/api/docs/pricing. Prices change: update this
table when you change models, because the spend cap is only as good as these numbers.
"""

PRICES_PER_MTOK: dict[tuple[str, str], tuple[float, float]] = {
    ("anthropic", "claude-opus-5-5"): (4.00, 20.00),
    ("anthropic", "claude-sonnet-5-5"): (2.00, 10.00),
    ("anthropic", "claude-haiku-5-5"): (0.10, 0.50),  # prompts up to 100K tokens
    ("openai", "gpt-6-luna"): (0.10, 0.50),
    ("openai", "gpt-5-nano"): (0.05, 0.40),
    ("openai", "gpt-5-mini"): (0.25, 2.00),
}

FREE_PROVIDERS = {"ollama", "fake"}


class UnknownPriceError(KeyError):
    """A paid model with no price entry. Refusing is safer than assuming it costs nothing."""


def price_per_mtok(provider: str, model: str) -> tuple[float, float]:
    if provider in FREE_PROVIDERS:
        return (0.0, 0.0)
    try:
        return PRICES_PER_MTOK[(provider, model)]
    except KeyError:
        raise UnknownPriceError(
            f"no price for {provider}/{model}; add it to app/llm/pricing.py"
        ) from None


def cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = price_per_mtok(provider, model)
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000
