
import pytest

from langchain_core.prompts import ChatPromptTemplate

from utils.token_limiter import (
    TokenLimitExceededError,
    count_tokens,
    enforce_token_limit,
)


def test_count_tokens_returns_positive_count():
    result = count_tokens("Hello, how are you?")

    assert isinstance(result, int)
    assert result > 0


def test_enforce_token_limit_allows_prompt_within_limit():
    prompt_template = ChatPromptTemplate.from_template(
        "Customer email: {email}"
    )

    formatted_prompt = prompt_template.invoke(
        {"email": "I need help with my account."}
    )

    token_count = enforce_token_limit(
        formatted_prompt,
        max_tokens=100,
    )

    assert isinstance(token_count, int)
    assert token_count <= 100


def test_enforce_token_limit_rejects_oversized_prompt():
    prompt_template = ChatPromptTemplate.from_template(
        "{email}"
    )

    formatted_prompt = prompt_template.invoke(
        {"email": "customer support request " * 1000}
    )

    with pytest.raises(TokenLimitExceededError):
        enforce_token_limit(
            formatted_prompt,
            max_tokens=10,
        )
