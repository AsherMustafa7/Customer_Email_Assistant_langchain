
from prompts.analysis_prompt import analysis_prompt
from prompts.reply_prompt import reply_prompt
from prompts.reply_guidelines import REPLY_GUIDELINES


def test_analysis_prompt_variables():
    assert set(analysis_prompt.input_variables) == {
        "sender_name",
        "subject",
        "body",
    }


def test_analysis_prompt_formats_customer_email():
    formatted_messages = analysis_prompt.format_messages(
        sender_name="Anita",
        subject="Charged twice for my order",
        body="I was charged twice for order 4821.",
    )

    assert len(formatted_messages) == 2
    assert "Anita" in formatted_messages[1].content
    assert "order 4821" in formatted_messages[1].content


def test_reply_prompt_uses_partial_guidelines():
    assert "reply_guidelines" not in reply_prompt.input_variables

    assert set(reply_prompt.input_variables) == {
        "sender_name",
        "subject",
        "body",
        "analysis",
    }


def test_reply_prompt_formats_analysis_and_email():
    formatted_messages = reply_prompt.format_messages(
        sender_name="Anita",
        subject="Charged twice for my order",
        body="I was charged twice for order 4821.",
        analysis=(
            "Category: billing\n"
            "Sentiment: negative\n"
            "Urgency: high\n"
            "Summary: Customer was charged twice.\n"
            "Key details: order 4821"
        ),
    )

    assert len(formatted_messages) == 2
    assert "Anita" in formatted_messages[1].content
    assert "order 4821" in formatted_messages[1].content
    assert REPLY_GUIDELINES in formatted_messages[1].content


def test_reply_guidelines_are_not_empty():
    assert len(REPLY_GUIDELINES.strip()) > 0
