"""Usage logging and the monthly spend cap, as a wrapper around any provider.

Every call is written to the `llm_usage` table (tokens, cost, latency, prompt ID). Before a
call to a paid provider, the wrapper estimates its worst-case cost and refuses if this month's
recorded spend plus that estimate would exceed the cap. The cap lives in Postgres, not in
memory, so it holds across processes: the API server and an eval run share one budget.

Known limit: two processes can both pass the check at the same moment and together overshoot
by up to one call each. For a cap of a few dollars that is acceptable; a hard guarantee would
need a lock or a reservation row.
"""

import psycopg
from pydantic import BaseModel

from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, SpendCapExceeded
from app.llm.pricing import FREE_PROVIDERS, cost_usd

MONTH_SPEND_SQL = """
    SELECT coalesce(sum(cost_usd), 0)::float FROM llm_usage
    WHERE created_at >= date_trunc('month', now())
"""

INSERT_USAGE_SQL = """
    INSERT INTO llm_usage (provider, model, prompt_id, input_tokens, output_tokens,
                           cost_usd, latency_ms, outcome)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


def estimate_cost(
    provider: str, model: str, system: str, messages: list[Message], max_tokens: int
) -> float:
    """Upper-bound estimate before the call: about 3 characters per token (real text is
    nearer 4, so this overestimates input) and the full max_tokens of output."""
    chars = len(system) + sum(len(m.content) for m in messages)
    return cost_usd(provider, model, chars // 3 + 1, max_tokens)


class MeteredProvider:
    def __init__(self, inner: LLMProvider, conn: psycopg.Connection, cap_usd: float) -> None:
        self._inner, self._conn, self._cap = inner, conn, cap_usd
        self.name, self.model = inner.name, inner.model

    def month_spend(self) -> float:
        return self._conn.execute(MONTH_SPEND_SQL).fetchone()[0]

    def _record(self, r: LLMResponse, outcome: str) -> None:
        self._conn.execute(
            INSERT_USAGE_SQL,
            (
                r.provider,
                r.model,
                r.metadata.get("prompt_id"),
                r.input_tokens,
                r.output_tokens,
                r.cost_usd,
                r.latency_ms,
                outcome,
            ),
        )

    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> LLMResponse:
        if self.name not in FREE_PROVIDERS:
            estimate = estimate_cost(self.name, self.model, system, messages, max_tokens)
            spent = self.month_spend()
            if spent + estimate > self._cap:
                raise SpendCapExceeded(
                    f"{self.name}/{self.model}: spent ${spent:.4f} this month, this call could "
                    f"cost up to ${estimate:.4f}, cap is ${self._cap:.2f} (PAID_SPEND_CAP_USD)"
                )
        try:
            result = self._inner.generate(
                system=system,
                messages=messages,
                response_model=response_model,
                max_tokens=max_tokens,
                metadata=metadata,
            )
        except LLMError as exc:
            if exc.usage is not None:  # the call was billed even though it failed
                self._record(exc.usage, type(exc).__name__)
            raise
        self._record(result, "ok")
        return result
