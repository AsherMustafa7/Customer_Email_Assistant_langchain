
import logging

from pydantic import ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable, RunnableLambda

from models.llm import get_chat_model
from models.schemas import EmailAnalysis
from prompts.analysis_prompt import analysis_prompt
from utils.token_limiter import enforce_token_limit


logger = logging.getLogger(__name__)


def create_analysis_chain(
    structured_model: Runnable | None = None,
):
    """
    Create the email analysis chain with validation and retry.

    If a structured model is not supplied, create one
    using Gemini and the EmailAnalysis Pydantic schema.
    """

    if structured_model is None:
        chat_model = get_chat_model()

        structured_model = chat_model.with_structured_output(
            EmailAnalysis
        )

    def analyze_email(email_data: dict) -> EmailAnalysis:
        logger.info("Email analysis started.")

        formatted_prompt = analysis_prompt.invoke(email_data)

        for attempt in range(2):
            try:
                logger.debug(
                    "Checking token limit for analysis prompt."
                )

                enforce_token_limit(formatted_prompt)

                logger.debug(
                    "Invoking Gemini for email analysis."
                )

                response = structured_model.invoke(formatted_prompt)

                logger.debug(
                    "Gemini returned an analysis response."
                )

                validated_result = EmailAnalysis.model_validate(
                    response
                )

                logger.info(
                    "Email analysis completed successfully."
                )

                return validated_result

            except (ValidationError, OutputParserException) as error:
                logger.warning(
                    "Email analysis validation failed on attempt %d.",
                    attempt + 1,
                )

                if attempt == 1:
                    logger.error(
                        "Email analysis failed after one retry."
                    )

                    raise RuntimeError(
                        "Email analysis failed validation "
                        "after one retry."
                    ) from error

                validation_feedback = (
                    "Your previous response failed Pydantic validation.\n"
                    "Please correct the response according to these errors:\n"
                    f"{error}\n"
                    "Return a complete response that follows the "
                    "required EmailAnalysis schema."
                )

                formatted_prompt = formatted_prompt.__class__(
                    messages=[
                        *formatted_prompt.messages,
                        HumanMessage(content=validation_feedback),
                    ]
                )

        logger.error("Email analysis could not be completed.")

        raise RuntimeError(
            "Email analysis could not be completed."
        )

    return RunnableLambda(analyze_email)
