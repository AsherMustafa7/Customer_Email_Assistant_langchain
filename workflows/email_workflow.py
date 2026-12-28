
from langchain_core.runnables import Runnable, RunnableLambda

from models.schemas import EmailResponse
from workflows.analysis_chain import create_analysis_chain
from workflows.reply_chain import create_reply_chain


def create_email_workflow(
    analysis_chain: Runnable | None = None,
    reply_chain: Runnable | None = None,
):
    """
    Create the complete customer email processing workflow.

    The workflow:
    1. Analyses the incoming customer email.
    2. Generates a reply using the validated analysis.
    3. Combines both results into EmailResponse.
    """

    if analysis_chain is None:
        analysis_chain = create_analysis_chain()

    if reply_chain is None:
        reply_chain = create_reply_chain()

    def process_email(email_data: dict) -> EmailResponse:

        # Stage 1: Analyse the incoming customer email.
        email_analysis = analysis_chain.invoke(email_data)

        # Stage 2: Prepare the input for reply generation.
        reply_input = {
            "sender_name": email_data["sender_name"],
            "subject": email_data["subject"],
            "body": email_data["body"],
            "analysis": email_analysis.model_dump_json(indent=2),
        }

        # Stage 3: Generate the customer reply.
        reply_draft = reply_chain.invoke(reply_input)

        # Stage 4: Combine both results.
        email_response = EmailResponse(
            analysis=email_analysis,
            reply=reply_draft,
        )

        return email_response

    return RunnableLambda(process_email)
