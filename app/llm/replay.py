"""Record real LLM responses to a "cassette" file, then replay them without any model.

CI uses replay mode: the eval runs against responses recorded once on a developer machine, so
it needs no API keys, costs nothing, and gives the same output every run. A request that was
never recorded raises CassetteMiss instead of silently calling a model, so a prompt change
that alters the request is caught: it must be re-recorded on purpose.

The key is a hash of everything that shapes the response: provider, model, system prompt,
messages, output schema and max_tokens.
"""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from pydantic import BaseModel

from app.llm.base import LLMError, LLMProvider, LLMResponse, Message


class CassetteMiss(LLMError):
    """Replay mode got a request that is not in the cassette."""


def request_key(
    provider: str,
    model: str,
    system: str,
    messages: list[Message],
    response_model: type[BaseModel] | None,
    max_tokens: int,
) -> str:
    payload = {
        "provider": provider,
        "model": model,
        "system": system,
        "messages": [asdict(m) for m in messages],
        "schema": response_model.model_json_schema() if response_model else None,
        "max_tokens": max_tokens,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[entry["key"]] = entry
    return entries


class RecordingProvider:
    """Calls the real provider and appends each new response to the cassette."""

    def __init__(self, inner: LLMProvider, cassette: Path) -> None:
        self._inner, self._path = inner, cassette
        self.name, self.model = inner.name, inner.model
        self._known = set(_load(cassette))

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        result = self._inner.generate(
            system=system,
            messages=messages,
            response_model=response_model,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        key = request_key(self.name, self.model, system, messages, response_model, max_tokens)
        if key not in self._known:
            entry = {k: v for k, v in asdict(result).items() if k not in ("parsed", "metadata")}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, **entry}, ensure_ascii=False) + "\n")
            self._known.add(key)
        return result


class ReplayProvider:
    """Answers only from the cassette. Never calls a model."""

    def __init__(self, name: str, model: str, cassette: Path) -> None:
        self.name, self.model = name, model
        self._entries = _load(cassette)
        self._path = cassette

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        key = request_key(self.name, self.model, system, messages, response_model, max_tokens)
        entry = self._entries.get(key)
        if entry is None:
            raise CassetteMiss(f"no recorded response for {key[:12]} in {self._path}")
        result = LLMResponse(
            **{k: v for k, v in entry.items() if k != "key"},
            parsed=None,
            metadata=dict(metadata or {}),
        )
        if response_model is None:
            return result
        return replace(result, parsed=response_model.model_validate_json(result.text))
