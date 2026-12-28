
import logging

from pydantic import ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable, RunnableLambda

from models.llm import get_chat_model
from models.schemas import ReplyDraft
from prompts.reply_prompt import reply_prompt
from utils.token_limiter import enforce_token_limit


logger = logging.getLogger(__name__)


def create_reply_chain(
    structured_model: Runnable | None = None,
):
    """
    Create the customer reply generation chain with structured
    output, Pydantic validation, and one retry.

    If a structured model is not supplied, create one
    using Gemini and the ReplyDraft Pydantic schema.
    """

    if structured_model is None:
        chat_model = get_chat_model()

        structured_model = chat_model.with_structured_output(
            ReplyDraft
        )

    def generate_reply(email_data: dict) -> ReplyDraft:
        logger.info("Reply generation started.")

        formatted_prompt = reply_prompt.invoke(email_data)

        for attempt in range(2):
            try:
                logger.debug(
                    "Checking token limit for reply prompt."
                )

                enforce_token_limit(formatted_prompt)

                logger.debug(
                    "Invoking Gemini for reply generation."
                )

                response = structured_model.invoke(formatted_prompt)

                logger.debug(
                    "Gemini returned a reply response."
                )

                validated_result = ReplyDraft.model_validate(
                    response
                )

                logger.info(
                    "Reply generation completed successfully."
                )

                return validated_result

            except (ValidationError, OutputParserException) as error:
                logger.warning(
                    "Reply validation failed on attempt %d.",
                    attempt + 1,
                )

                if attempt == 1:
                    logger.error(
                        "Reply generation failed after one retry."
                    )

                    raise RuntimeError(
                        "Reply generation failed validation "
                        "after one retry."
                    ) from error

                validation_feedback = (
                    "Your previous response failed Pydantic validation.\n"
                    "Please correct the response according to these errors:\n"
                    f"{error}\n"
                    "Return a complete response that follows the "
                    "required ReplyDraft schema."
                )

                formatted_prompt = formatted_prompt.__class__(
                    messages=[
                        *formatted_prompt.messages,
                        HumanMessage(content=validation_feedback),
                    ]
                )

        logger.error("Reply generation could not be completed.")

        raise RuntimeError(
            "Reply generation could not be completed."
        )

    return RunnableLambda(generate_reply)
