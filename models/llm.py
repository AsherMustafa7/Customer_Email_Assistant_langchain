
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings


def get_chat_model() -> ChatGoogleGenerativeAI:
    """Create and return the configured Gemini chat model."""

    settings = get_settings()

    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. "
            "Please configure it in your .env file."
        )

    return ChatGoogleGenerativeAI(
        model=settings.google_model,
        google_api_key=settings.google_api_key.get_secret_value(),
        temperature=0,
    )
