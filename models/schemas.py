
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class CustomerEmail(BaseModel):
    """Represents an incoming customer email."""

    sender_name: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)

    model_config = ConfigDict(str_strip_whitespace=True)


class EmailAnalysis(BaseModel):
    """Contains the classification and extracted details of an email."""

    category: Literal[
        "billing",
        "technical",
        "refund",
        "feature_request",
        "general",
    ]

    sentiment: Literal[
        "positive",
        "neutral",
        "negative",
    ]

    urgency: Literal[
        "low",
        "medium",
        "high",
    ]

    summary: str = Field(min_length=1)
    key_details: list[str]


class ReplyDraft(BaseModel):
    """Represents the generated customer email reply."""

    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    needs_human_review: bool


class EmailResponse(BaseModel):
    """Combines the email analysis and generated reply."""

    analysis: EmailAnalysis
    reply: ReplyDraft
