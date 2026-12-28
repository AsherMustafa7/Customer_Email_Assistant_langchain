
import tiktoken

from app.config import get_settings


class TokenLimitExceededError(ValueError):
    """Raised when a prompt exceeds the configured token budget."""


def count_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a text string.

    Uses the cl100k_base encoding as an approximation.
    This is not Gemini's exact tokenizer.
    """

    encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)

    return len(tokens)


def enforce_token_limit(
    prompt,
    max_tokens: int | None = None,
) -> int:
    """
    Check whether a formatted prompt is within the token budget.

    Returns the estimated token count if the prompt is allowed.
    Raises TokenLimitExceededError if the limit is exceeded.
    """

    if max_tokens is None:
        max_tokens = get_settings().max_input_tokens

    prompt_text = prompt.to_string()

    estimated_tokens = count_tokens(prompt_text)

    if estimated_tokens > max_tokens:
        raise TokenLimitExceededError(
            f"Prompt exceeds the configured input token limit. "
            f"Estimated tokens: {estimated_tokens}. "
            f"Maximum allowed tokens: {max_tokens}."
        )

    return estimated_tokens
