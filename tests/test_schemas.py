
import pytest
from pydantic import ValidationError

from models.schemas import (
    CustomerEmail,
    EmailAnalysis,
    ReplyDraft,
    EmailResponse,
)
from data.sample_emails import SAMPLE_EMAILS


def test_customer_email_validation():
    email = CustomerEmail(
        sender_name="Anita",
        subject="Duplicate charge",
        body="I was charged twice.",
    )

    assert email.sender_name == "Anita"
    assert email.subject == "Duplicate charge"


def test_customer_email_rejects_empty_sender():
    with pytest.raises(ValidationError):
        CustomerEmail(
            sender_name="",
            subject="Duplicate charge",
            body="I was charged twice.",
        )


def test_email_analysis_validation():
    analysis = EmailAnalysis(
        category="billing",
        sentiment="negative",
        urgency="high",
        summary="Customer was charged twice.",
        key_details=["order 4821", "duplicate charge"],
    )

    assert analysis.category == "billing"
    assert analysis.urgency == "high"


def test_email_analysis_rejects_invalid_category():
    with pytest.raises(ValidationError):
        EmailAnalysis(
            category="payment",
            sentiment="negative",
            urgency="high",
            summary="Customer reports a payment issue.",
            key_details=["payment"],
        )


def test_reply_draft_validation():
    reply = ReplyDraft(
        subject="Re: Duplicate charge",
        body="Hi Anita, we understand your concern.",
        needs_human_review=True,
    )

    assert reply.needs_human_review is True


def test_combined_email_response():
    response = EmailResponse(
        analysis=EmailAnalysis(
            category="billing",
            sentiment="negative",
            urgency="high",
            summary="Customer was charged twice.",
            key_details=["order 4821"],
        ),
        reply=ReplyDraft(
            subject="Re: Duplicate charge",
            body="Hi Anita, we understand your concern.",
            needs_human_review=True,
        ),
    )

    assert response.analysis.category == "billing"
    assert response.reply.needs_human_review is True


def test_sample_emails_are_valid():
    assert len(SAMPLE_EMAILS) == 5

    for email in SAMPLE_EMAILS:
        assert isinstance(email, CustomerEmail)
