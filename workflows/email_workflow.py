
import logging

from langchain_core.runnables import Runnable, RunnableLambda

from models.schemas import CustomerEmail, EmailResponse
from utils.guardrails import (
    validate_customer_email,
    validate_reply_draft,
)
from workflows.analysis_chain import create_analysis_chain
from workflows.reply_chain import create_reply_chain


logger = logging.getLogger(__name__)


def create_email_workflow(
    analysis_chain: Runnable | None = None,
    reply_chain: Runnable | None = None,
):
    """
    Create the complete customer email processing workflow.

    The workflow:
    1. Validates the incoming customer email.
    2. Analyses the incoming email.
    3. Generates a reply using the validated analysis.
    4. Validates the generated reply.
    5. Combines both results into EmailResponse.
    """

    if analysis_chain is None:
        analysis_chain = create_analysis_chain()

    if reply_chain is None:
        reply_chain = create_reply_chain()

    def process_email(email_data: dict) -> EmailResponse:
        logger.info("Email processing workflow started.")

        # Stage 1: Validate the incoming customer email.
        customer_email = CustomerEmail.model_validate(email_data)

        validate_customer_email(customer_email)

        logger.info(
            "Incoming email passed validation and guardrails."
        )

        # Stage 2: Analyse the incoming customer email.
        email_analysis = analysis_chain.invoke(
            customer_email.model_dump()
        )

        logger.info("Email analysis stage completed.")

        # Stage 3: Prepare the input for reply generation.
        reply_input = {
            "sender_name": customer_email.sender_name,
            "subject": customer_email.subject,
            "body": customer_email.body,
            "analysis": email_analysis.model_dump_json(indent=2),
        }

        # Stage 4: Generate the customer reply.
        reply_draft = reply_chain.invoke(reply_input)

        logger.info("Reply generation stage completed.")

        # Stage 5: Validate the generated reply.
        validate_reply_draft(reply_draft)

        logger.info(
            "Generated reply passed output guardrails."
        )

        # Stage 6: Combine both results.
        email_response = EmailResponse(
            analysis=email_analysis,
            reply=reply_draft,
        )

        logger.info(
            "Email processing workflow completed successfully."
        )

        return email_response

    return RunnableLambda(process_email)
