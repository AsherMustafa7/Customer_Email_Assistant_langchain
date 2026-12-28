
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
