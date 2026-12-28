
from langchain_core.runnables import Runnable

from models.llm import get_chat_model
from models.schemas import EmailAnalysis
from prompts.analysis_prompt import analysis_prompt


def create_analysis_chain(
    structured_model: Runnable | None = None,
):
    """
    Create the email analysis chain.

    If a structured model is not supplied, create one
    using Gemini and the EmailAnalysis Pydantic schema.
    """

    if structured_model is None:
        chat_model = get_chat_model()

        structured_model = chat_model.with_structured_output(
            EmailAnalysis
        )

    analysis_chain = analysis_prompt | structured_model

    return analysis_chain
