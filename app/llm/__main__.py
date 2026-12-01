"""Try a provider by hand; the call is metered like any other.

uv run python -m app.llm "Classify: where is KF100000001?"
uv run python -m app.llm --provider anthropic --model claude-haiku-5-5 "Say hi"
uv run python -m app.llm --intent "I want my parcel KF100000001 delivered on 2026-12-03"
"""

import argparse

from pydantic import BaseModel

from app.config import get_settings
from app.db import connect, init_schema
from app.llm.base import Message
from app.llm.factory import build_provider
from app.prompts import load_prompt


class IntentPreview(BaseModel):
    """Shape of the classifier output; the agent's real schema arrives in milestone 5."""

    intent: str
    tracking_id: str | None
    requested_date: str | None


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one message to an LLM provider")
    parser.add_argument("text")
    parser.add_argument("--provider", choices=["ollama", "anthropic", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--intent", action="store_true", help="use the classify_intent prompt")
    args = parser.parse_args()

    settings = get_settings()
    with connect() as conn:
        init_schema(conn)
        provider = build_provider(settings, conn, provider=args.provider, model=args.model)
        if args.intent:
            prompt = load_prompt("classify_intent")
            system, user, schema = (
                prompt.system,
                prompt.render_user(question=args.text),
                IntentPreview,
            )
            metadata = {"prompt_id": prompt.id}
        else:
            system, user, schema, metadata = "You are a concise assistant.", args.text, None, {}
        r = provider.generate(
            system=system,
            messages=[Message("user", user)],
            response_model=schema,
            metadata=metadata,
        )
    print(r.parsed if r.parsed is not None else r.text)
    print(
        f"\n[{r.provider}/{r.model}] in={r.input_tokens} out={r.output_tokens} "
        f"cost=${r.cost_usd:.6f} latency={r.latency_ms:.0f}ms prompt={metadata.get('prompt_id')}"
    )


if __name__ == "__main__":
    main()
