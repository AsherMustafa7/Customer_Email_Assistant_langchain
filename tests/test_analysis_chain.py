
from langchain_core.runnables import RunnableLambda

from models.schemas import EmailAnalysis
from workflows.analysis_chain import create_analysis_chain


def test_analysis_chain_returns_email_analysis():
    expected_analysis = EmailAnalysis(
        category="billing",
        sentiment="negative",
        urgency="high",
        summary="Customer was charged twice for order 4821.",
        key_details=["order 4821", "duplicate charge"],
    )

    fake_structured_model = RunnableLambda(
        lambda formatted_prompt: expected_analysis
    )

    analysis_chain = create_analysis_chain(
        structured_model=fake_structured_model
    )

    result = analysis_chain.invoke(
        {
            "sender_name": "Anita",
            "subject": "Charged twice for my order",
            "body": "I was charged twice for order 4821.",
        }
    )

    assert isinstance(result, EmailAnalysis)
    assert result.category == "billing"
    assert result.sentiment == "negative"
    assert result.urgency == "high"
    assert result.key_details == ["order 4821", "duplicate charge"]


def test_analysis_chain_retries_after_validation_error():
    expected_analysis = {
        "category": "billing",
        "sentiment": "negative",
        "urgency": "high",
        "summary": "Customer was charged twice for order 4821.",
        "key_details": ["order 4821", "duplicate charge"],
    }

    model_calls = []

    def fake_model_response(formatted_prompt):
        model_calls.append(formatted_prompt)

        if len(model_calls) == 1:
            return {
                "category": "complaint",
                "sentiment": "negative",
                "urgency": "critical",
                "summary": "Customer reports a duplicate charge.",
                "key_details": ["order 4821"],
            }

        return expected_analysis

    fake_structured_model = RunnableLambda(fake_model_response)

    analysis_chain = create_analysis_chain(
        structured_model=fake_structured_model
    )

    result = analysis_chain.invoke(
        {
            "sender_name": "Anita",
            "subject": "Charged twice for my order",
            "body": "I was charged twice for order 4821.",
        }
    )

    assert isinstance(result, EmailAnalysis)
    assert result.category == "billing"
    assert len(model_calls) == 2

    retry_feedback = model_calls[1].messages[-1].content

    assert "Pydantic validation" in retry_feedback
    assert "complaint" in retry_feedback
    assert "critical" in retry_feedback


def test_analysis_chain_raises_error_after_failed_retry():
    model_calls = []

    def fake_model_response(formatted_prompt):
        model_calls.append(formatted_prompt)

        return {
            "category": "complaint",
            "sentiment": "negative",
            "urgency": "critical",
            "summary": "Customer reports a duplicate charge.",
            "key_details": ["order 4821"],
        }

    fake_structured_model = RunnableLambda(fake_model_response)

    analysis_chain = create_analysis_chain(
        structured_model=fake_structured_model
    )

    try:
        analysis_chain.invoke(
            {
                "sender_name": "Anita",
                "subject": "Charged twice for my order",
                "body": "I was charged twice for order 4821.",
            }
        )
    except RuntimeError as error:
        assert "failed validation after one retry" in str(error)
    else:
        raise AssertionError("Expected RuntimeError was not raised.")

    assert len(model_calls) == 2
