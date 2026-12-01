"""Spend cap, usage records and record/replay. Metering tests use the real `copilot_test` DB."""

import pytest
from pydantic import BaseModel

from app.config import Settings
from app.llm.base import LLMResponse, Message, SpendCapExceeded, TruncatedOutputError
from app.llm.factory import ProviderConfigError, build_provider
from app.llm.metering import MeteredProvider
from app.llm.replay import CassetteMiss, RecordingProvider, ReplayProvider

MESSAGES = [Message("user", "hello")]


class Answer(BaseModel):
    answer: str


class ScriptedProvider:
    """Returns a fixed response; counts calls. Stands in for a real model."""

    def __init__(self, name="anthropic", model="claude-haiku-5-5", cost=0.01, error=None):
        self.name, self.model, self.calls = name, model, 0
        self._cost, self._error = cost, error

    def generate(self, *, system, messages, response_model=None, max_tokens=1024, metadata=None):
        self.calls += 1
        result = LLMResponse(
            text='{"answer": "42"}',
            parsed=response_model(answer="42") if response_model else None,
            provider=self.name,
            model=self.model,
            input_tokens=100,
            output_tokens=10,
            cost_usd=self._cost,
            latency_ms=5.0,
            metadata=dict(metadata or {}),
        )
        if self._error:
            raise self._error("stopped", result)
        return result


@pytest.fixture
def usage_db(test_db_url):
    from app.db import connect

    with connect(test_db_url) as conn:
        conn.execute("TRUNCATE llm_usage")
        yield conn


def month_rows(conn):
    return conn.execute(
        "SELECT provider, prompt_id, cost_usd::float, outcome FROM llm_usage"
    ).fetchall()


def test_every_call_is_recorded_with_its_prompt_id(usage_db):
    provider = MeteredProvider(ScriptedProvider(), usage_db, cap_usd=1.0)
    provider.generate(system="s", messages=MESSAGES, metadata={"prompt_id": "answer@v1+abc"})
    assert month_rows(usage_db) == [("anthropic", "answer@v1+abc", 0.01, "ok")]


def test_cap_blocks_the_call_before_it_is_made(usage_db):
    usage_db.execute(
        "INSERT INTO llm_usage (provider, model, input_tokens, output_tokens, cost_usd,"
        " latency_ms, outcome) VALUES ('anthropic', 'x', 0, 0, 0.995, 1, 'ok')"
    )
    inner = ScriptedProvider()
    provider = MeteredProvider(inner, usage_db, cap_usd=1.0)
    # haiku: max_tokens=1024 alone could cost 1024 * $0.50/1M = $0.0005; 0.995 + that < 1.0
    provider.generate(system="s", messages=MESSAGES, max_tokens=1024)
    # opus-priced worst case for 1024 output tokens is ~$0.02: over the remaining budget
    expensive = MeteredProvider(ScriptedProvider(model="claude-opus-5-5"), usage_db, cap_usd=1.0)
    with pytest.raises(SpendCapExceeded):
        expensive.generate(system="s", messages=MESSAGES, max_tokens=1024)
    assert inner.calls == 1


def test_free_providers_are_never_capped(usage_db):
    inner = ScriptedProvider(name="ollama", model="qwen2.5:3b", cost=0.0)
    provider = MeteredProvider(inner, usage_db, cap_usd=0.0)
    provider.generate(system="s", messages=MESSAGES)
    assert inner.calls == 1


def test_billed_failures_are_still_recorded(usage_db):
    provider = MeteredProvider(ScriptedProvider(error=TruncatedOutputError), usage_db, cap_usd=1.0)
    with pytest.raises(TruncatedOutputError):
        provider.generate(system="s", messages=MESSAGES)
    assert month_rows(usage_db) == [("anthropic", None, 0.01, "TruncatedOutputError")]


def test_record_then_replay_returns_the_same_response(tmp_path):
    cassette = tmp_path / "c.jsonl"
    inner = ScriptedProvider()
    recorder = RecordingProvider(inner, cassette)
    live = recorder.generate(system="s", messages=MESSAGES, response_model=Answer)
    recorder.generate(system="s", messages=MESSAGES, response_model=Answer)  # duplicate
    assert len(cassette.read_text().splitlines()) == 1

    replay = ReplayProvider("anthropic", "claude-haiku-5-5", cassette)
    replayed = replay.generate(system="s", messages=MESSAGES, response_model=Answer)
    assert replayed.parsed == live.parsed
    assert (replayed.input_tokens, replayed.cost_usd) == (live.input_tokens, live.cost_usd)


def test_replay_miss_fails_loudly(tmp_path):
    replay = ReplayProvider("anthropic", "claude-haiku-5-5", tmp_path / "empty.jsonl")
    with pytest.raises(CassetteMiss):
        replay.generate(system="a different prompt", messages=MESSAGES)


def test_factory_rejects_paid_provider_without_key(usage_db):
    settings = Settings(_env_file=None, default_provider="anthropic", anthropic_api_key="")
    with pytest.raises(ProviderConfigError):
        build_provider(settings, usage_db)


def test_factory_replay_mode_needs_no_key(usage_db, tmp_path):
    settings = Settings(
        _env_file=None,
        default_provider="openai",
        llm_mode="replay",
        llm_cassette=str(tmp_path / "c.jsonl"),
    )
    provider = build_provider(settings, usage_db)
    assert isinstance(provider._inner, ReplayProvider)  # wrapped by TracedProvider
