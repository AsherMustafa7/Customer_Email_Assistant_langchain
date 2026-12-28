
from models.schemas import EmailAnalysis, EmailResponse, ReplyDraft
from app.cli import display_email_response


def test_display_email_response(capsys):
    response = EmailResponse(
        analysis=EmailAnalysis(
            category="billing",
            sentiment="negative",
            urgency="high",
            summary="Customer reports being charged twice.",
            key_details=["Order number 4821"],
        ),
        reply=ReplyDraft(
            subject="Re: Charged twice for my order",
            body="Hi Anita, we are sorry for the inconvenience.",
            needs_human_review=True,
        ),
    )

    display_email_response(response)

    captured_output = capsys.readouterr()

    assert "EMAIL ANALYSIS" in captured_output.out
    assert "billing" in captured_output.out
    assert "negative" in captured_output.out
    assert "GENERATED REPLY" in captured_output.out
    assert "Human Review: REQUIRED" in captured_output.out
    assert "No email has been sent" in captured_output.out


from app.cli import get_custom_email


def test_get_custom_email(monkeypatch):
    user_inputs = iter(
        [
            "Asher",
            "Unable to access my account",
            "I cannot log in to my account. Please help.",
        ]
    )

    monkeypatch.setattr(
        "builtins.input",
        lambda prompt: next(user_inputs),
    )

    customer_email = get_custom_email()

    assert customer_email is not None
    assert customer_email.sender_name == "Asher"
    assert customer_email.subject == "Unable to access my account"
    assert customer_email.body == (
        "I cannot log in to my account. Please help."
    )
