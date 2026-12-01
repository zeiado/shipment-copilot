"""Thin wrapper around the Langfuse SDK (v5, OpenTelemetry-based).

Spans nest automatically: Langfuse keeps the "current observation" in OpenTelemetry context,
so a `with observation(...)` inside another one becomes its child. App code only calls
`get_tracer().observation(...)`; when tracing is off (no keys, TRACING_ENABLED=false, tests,
CI) the same calls are no-ops, so nothing else needs to know whether Langfuse exists.

Everything sent to Langfuse passes through `mask_data` first (the SDK's `mask` hook), so
phone numbers and emails never leave the process in a trace.
"""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from app.security.masking import mask_data


class _NoopObservation:
    def update(self, **kwargs: Any) -> None:
        pass


class Tracer:
    def __init__(self, client=None) -> None:
        self._client = client  # a langfuse.Langfuse, or None when tracing is off

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def observation(self, name: str, *, as_type: str = "span", **fields: Any) -> Iterator[Any]:
        """as_type: span | generation | retriever | tool | agent. `fields` are passed to
        Langfuse (input, output, metadata, model, usage_details, cost_details, ...)."""
        if self._client is None:
            yield _NoopObservation()
            return
        with self._client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
            yield obs

    def trace_attributes(self, **attributes: Any):
        """Set trace-level fields (user_id, session_id, tags, metadata) for everything
        started inside this block."""
        if self._client is None:
            return nullcontext()
        from langfuse import propagate_attributes

        return propagate_attributes(**attributes)

    def current_trace_id(self) -> str | None:
        return self._client.get_current_trace_id() if self._client else None

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()


_tracer = Tracer()


def get_tracer() -> Tracer:
    return _tracer


def _mask(*, data: Any, **kwargs: Any) -> Any:
    return mask_data(data)


def init_tracing(settings, *, span_exporter=None) -> Tracer:
    """Create the process-wide tracer. Tracing is on only when TRACING_ENABLED is true and
    both Langfuse keys are set. Tests pass an in-memory `span_exporter` instead of a server."""
    global _tracer
    public = settings.langfuse_public_key
    secret = settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else ""
    if not (settings.tracing_enabled and public and secret):
        _tracer = Tracer()
        return _tracer
    from langfuse import Langfuse

    client = Langfuse(
        public_key=public,
        secret_key=secret,
        base_url=settings.langfuse_host,
        mask=_mask,
        environment="local",
        span_exporter=span_exporter,
    )
    _tracer = Tracer(client)
    return _tracer
