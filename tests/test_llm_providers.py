"""Providers tested offline: each SDK gets an httpx2 MockTransport, so the tests check the real
request the SDK builds and the real response parsing, without network, keys or models."""

import json

import httpx2
import pytest
from pydantic import BaseModel

from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import Message, RefusalError, StructuredOutputError, TruncatedOutputError
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.pricing import UnknownPriceError, cost_usd


class Intent(BaseModel):
    intent: str
    tracking_id: str | None


MESSAGES = [Message("user", "Where is KF100000001?")]
INTENT_JSON = '{"intent": "shipment_status", "tracking_id": "KF100000001"}'


def recording_transport(response_json: dict, status: int = 200):
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(status, json=response_json)

    return httpx2.MockTransport(handler), seen


# ---------- Ollama ----------


def ollama_reply(content: str, done_reason: str = "stop") -> dict:
    return {
        "model": "qwen2.5:3b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 42,
        "eval_count": 7,
    }


def test_ollama_sends_schema_and_parses_structured_output():
    transport, seen = recording_transport(ollama_reply(INTENT_JSON))
    provider = OllamaProvider("http://ollama", "qwen2.5:3b", transport=transport)

    r = provider.generate(system="sys", messages=MESSAGES, response_model=Intent)

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/chat"
    assert body["format"] == Intent.model_json_schema()
    assert body["stream"] is False
    assert body["options"]["num_ctx"] == 8192 and body["options"]["temperature"] == 0
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert r.parsed == Intent(intent="shipment_status", tracking_id="KF100000001")
    assert (r.input_tokens, r.output_tokens, r.cost_usd) == (42, 7, 0.0)


def test_ollama_invalid_json_raises_with_usage_attached():
    transport, _ = recording_transport(ollama_reply('{"intent": 5}'))
    provider = OllamaProvider("http://ollama", "qwen2.5:3b", transport=transport)
    with pytest.raises(StructuredOutputError) as exc:
        provider.generate(system="s", messages=MESSAGES, response_model=Intent)
    assert exc.value.usage.input_tokens == 42


def test_ollama_truncation_raises():
    transport, _ = recording_transport(ollama_reply('{"inte', done_reason="length"))
    provider = OllamaProvider("http://ollama", "qwen2.5:3b", transport=transport)
    with pytest.raises(TruncatedOutputError):
        provider.generate(system="s", messages=MESSAGES, response_model=Intent)


# ---------- Anthropic ----------


def anthropic_reply(text: str, model: str, stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 50},
    }


def anthropic(model: str, reply: dict):
    transport, seen = recording_transport(reply)
    client = httpx2.Client(transport=transport)
    return AnthropicProvider("test-key", model, http_client=client), seen


def test_anthropic_opus_uses_structured_output_and_server_fallbacks():
    provider, seen = anthropic("claude-opus-5-5", anthropic_reply(INTENT_JSON, "claude-opus-5-5"))

    r = provider.generate(system="sys", messages=MESSAGES, response_model=Intent)

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/messages"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in body
    assert r.parsed == Intent(intent="shipment_status", tracking_id="KF100000001")
    assert r.cost_usd == pytest.approx((1000 * 4.00 + 50 * 20.00) / 1e6)


def test_anthropic_haiku_has_no_fallback_parameter():
    provider, seen = anthropic("claude-haiku-5-5", anthropic_reply("hi", "claude-haiku-5-5"))
    r = provider.generate(system="sys", messages=MESSAGES)
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body
    assert "server-side-fallback" not in seen[0].headers.get("anthropic-beta", "")
    assert r.text == "hi" and r.parsed is None


def test_anthropic_refusal_raises_with_usage():
    reply = anthropic_reply("", "claude-opus-5-5", stop_reason="refusal")
    provider, _ = anthropic("claude-opus-5-5", reply)
    with pytest.raises(RefusalError) as exc:
        provider.generate(system="s", messages=MESSAGES)
    assert exc.value.usage.cost_usd > 0  # refusals are billed; metering must see them


def test_anthropic_max_tokens_raises():
    reply = anthropic_reply('{"inte', "claude-haiku-5-5", stop_reason="max_tokens")
    provider, _ = anthropic("claude-haiku-5-5", reply)
    with pytest.raises(TruncatedOutputError):
        provider.generate(system="s", messages=MESSAGES, response_model=Intent)


# ---------- OpenAI ----------


def openai_reply(text: str, status: str = "completed") -> dict:
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-6-luna",
        "output": [
            {
                "type": "message",
                "id": "msg_test",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 800,
            "output_tokens": 40,
            "total_tokens": 840,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def test_openai_structured_output():
    transport, seen = recording_transport(openai_reply(INTENT_JSON))
    provider = OpenAIProvider(
        "test-key", "gpt-6-luna", http_client=httpx2.Client(transport=transport)
    )

    r = provider.generate(system="sys", messages=MESSAGES, response_model=Intent)

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/responses"
    assert body["instructions"] == "sys"
    assert body["text"]["format"]["type"] == "json_schema"
    assert body["store"] is False
    assert r.parsed == Intent(intent="shipment_status", tracking_id="KF100000001")
    assert r.cost_usd == pytest.approx((800 * 0.10 + 40 * 0.50) / 1e6)


def test_openai_incomplete_raises():
    transport, _ = recording_transport(openai_reply('{"in', status="incomplete"))
    provider = OpenAIProvider("k", "gpt-6-luna", http_client=httpx2.Client(transport=transport))
    with pytest.raises(TruncatedOutputError):
        provider.generate(system="s", messages=MESSAGES, response_model=Intent)


# ---------- pricing ----------


def test_unknown_paid_model_has_no_price():
    with pytest.raises(UnknownPriceError):
        cost_usd("anthropic", "claude-made-up", 1, 1)
    assert cost_usd("ollama", "anything", 10_000, 10_000) == 0.0
