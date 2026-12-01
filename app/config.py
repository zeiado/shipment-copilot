"""Application settings, loaded from environment variables and `.env`.

Every secret goes through this class. Nothing else in the codebase reads
os.environ directly, so there is exactly one place to audit.
"""

from datetime import date
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Application database (Postgres + pgvector).
    database_url: str = "postgresql://copilot:copilot@127.0.0.1:5432/copilot"

    # LLM providers. Ollama is the default so local development costs nothing.
    default_provider: Literal["ollama", "anthropic", "openai"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Default model per provider; a request or eval config can override it.
    ollama_chat_model: str = "qwen2.5:3b"
    anthropic_model: str = "claude-haiku-5-5"
    openai_model: str = "gpt-6-luna"
    # live: call models. record: call models and save responses to the cassette.
    # replay: answer only from the cassette (CI), never call a model.
    llm_mode: Literal["live", "record", "replay"] = "live"
    llm_cassette: str = "evals/cassettes/default.jsonl"

    # Embeddings. The dimension is fixed by the model and by the `vector(768)` column type.
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768

    # Chunking. Word counts, not tokens: simple and model-independent. 150 words is about
    # 200 tokens, well inside the 2K-token context of nomic-embed-text in Ollama.
    chunk_size_words: int = 150
    chunk_overlap_words: int = 30

    # Cross-encoder used when reranking is on. About 90 MB, downloaded on first use.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # The date the reschedule rules treat as "today". Fixed by default so the synthetic
    # shipments (app/shipments.py) and the golden dataset give the same results on every run.
    # Set DEMO_TODAY= (empty) to use the real date.
    demo_today: date | None = date(2026, 12, 7)

    # Retrieval settings used by the agent.
    agent_strategy: Literal["fixed", "heading"] = "heading"
    agent_top_k: int = 5
    agent_rerank: bool = False

    # Hard ceiling on spend with paid providers per calendar month (app/llm/metering.py).
    paid_spend_cap_usd: float = 1.00

    # Tracing: on only when TRACING_ENABLED=true and both keys are set (app/tracing.py).
    # Off by default because the self-hosted Langfuse stack is heavy to keep running.
    tracing_enabled: bool = False
    langfuse_host: str = "http://127.0.0.1:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    # API auth: bearer token -> "user_id:tenant_id:clearance". Set as JSON in .env, e.g.
    # API_TOKENS={"dev-brightleaf-token": "alice:brightleaf:customer"}.
    api_tokens: dict[str, str] = {}


@lru_cache
def get_settings() -> Settings:
    """Cached so `.env` is read once; tests call `get_settings.cache_clear()`."""
    return Settings()
