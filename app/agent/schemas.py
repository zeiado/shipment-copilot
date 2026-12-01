"""What the models must return (structured output) and what the agent returns to callers."""

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["policy_question", "shipment_status", "reschedule_delivery", "out_of_scope"]


class IntentDecision(BaseModel):
    """Output schema of the classify_intent prompt."""

    intent: Intent
    tracking_id: str | None = Field(description="KF + 9 digits, copied exactly, or null")
    requested_date: str | None = Field(description="YYYY-MM-DD, or null")


class AnswerDraft(BaseModel):
    """Output schema of the answer prompt. The model cites chunk IDs only; the agent maps
    them to documents and drops any ID that was not actually retrieved."""

    answer: str
    citations: list[str] = Field(description="chunk_id values of the excerpts used")
    confidence: float = Field(description="0 to 1")
    refused: bool


class Citation(BaseModel):
    doc_id: str
    chunk_id: str


class AgentAnswer(BaseModel):
    """The final answer the API returns."""

    answer: str
    citations: list[Citation]
    confidence: float
    refused: bool
