
from langchain_core.runnables import RunnableLambda

from models.schemas import ReplyDraft
from workflows.reply_chain import create_reply_chain


def test_reply_chain_returns_reply_draft():
    expected_reply = ReplyDraft(
        subject="Re: Charged twice for my order",
        body=(
            "Hi Anita, I am sorry for the inconvenience. "
            "Our support team will need to investigate the duplicate charge."
        ),
        needs_human_review=True,
    )

    fake_structured_model = RunnableLambda(
        lambda formatted_prompt: expected_reply
    )

    reply_chain = create_reply_chain(
        structured_model=fake_structured_model
    )

    result = reply_chain.invoke(
        {
            "sender_name": "Anita",
            "subject": "Charged twice for my order",
            "body": "I was charged twice for order 4821.",
            "analysis": (
                '{"category": "billing", '
                '"sentiment": "negative", '
                '"urgency": "high"}'
            ),
        }
    )

    assert isinstance(result, ReplyDraft)
    assert result.subject == "Re: Charged twice for my order"
    assert result.needs_human_review is True


def test_reply_chain_retries_after_validation_error():
    expected_reply = {
        "subject": "Re: Charged twice for my order",
        "body": "Hi Anita, we are sorry for the inconvenience.",
        "needs_human_review": True,
    }

    model_calls = []

    def fake_model_response(formatted_prompt):
        model_calls.append(formatted_prompt)

        if len(model_calls) == 1:
            return {
                "subject": "",
                "body": "Hi Anita, we are sorry.",
                "needs_human_review": "yes",
            }

        return expected_reply

    fake_structured_model = RunnableLambda(fake_model_response)

    reply_chain = create_reply_chain(
        structured_model=fake_structured_model
    )

    result = reply_chain.invoke(
        {
            "sender_name": "Anita",
            "subject": "Charged twice for my order",
            "body": "I was charged twice for order 4821.",
            "analysis": '{"category": "billing"}',
        }
    )

    assert isinstance(result, ReplyDraft)
    assert result.subject == "Re: Charged twice for my order"
    assert len(model_calls) == 2

    retry_feedback = model_calls[1].messages[-1].content

    assert "Pydantic validation" in retry_feedback
    assert "subject" in retry_feedback


def test_reply_chain_raises_error_after_failed_retry():
    model_calls = []

    def fake_model_response(formatted_prompt):
        model_calls.append(formatted_prompt)

        return {
            "subject": "",
            "body": "Hi Anita, we are sorry.",
            "needs_human_review": "yes",
        }

    fake_structured_model = RunnableLambda(fake_model_response)

    reply_chain = create_reply_chain(
        structured_model=fake_structured_model
    )

    try:
        reply_chain.invoke(
            {
                "sender_name": "Anita",
                "subject": "Charged twice for my order",
                "body": "I was charged twice for order 4821.",
                "analysis": '{"category": "billing"}',
            }
        )
    except RuntimeError as error:
        assert "failed validation after one retry" in str(error)
    else:
        raise AssertionError("Expected RuntimeError was not raised.")

    assert len(model_calls) == 2
