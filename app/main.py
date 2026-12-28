
import logging

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from app.logging_config import configure_logging
from models.schemas import CustomerEmail, EmailResponse
from utils.guardrails import GuardrailViolationError
from utils.token_limiter import TokenLimitExceededError
from workflows.email_workflow import create_email_workflow


configure_logging()

logger = logging.getLogger(__name__)


app = FastAPI(
    title="AI Customer Email Assistant",
    description=(
        "An API that analyses customer emails "
        "and generates suitable reply drafts."
    ),
    version="1.0.0",
)


@lru_cache
def get_email_workflow():
    """
    Create and cache the email processing workflow.

    The workflow is initialized when the first request needs it
    and reused for subsequent requests.
    """

    logger.info("Initializing email processing workflow.")

    return create_email_workflow()


@app.get("/health")
def health_check() -> dict:
    """Check whether the API application is running."""

    return {
        "status": "healthy",
        "application": "AI Customer Email Assistant",
    }


@app.post(
    "/api/v1/emails/process",
    response_model=EmailResponse,
)
def process_email(
    customer_email: CustomerEmail,
    email_workflow=Depends(get_email_workflow),
) -> EmailResponse:
    """
    Analyse a customer email and generate a reply draft.
    """

    logger.info("API received a customer email processing request.")

    try:
        email_response = email_workflow.invoke(
            customer_email.model_dump()
        )

        logger.info(
            "API successfully processed the customer email."
        )

        return email_response

    except GuardrailViolationError as error:
        logger.warning(
            "API request rejected by application guardrails."
        )

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except TokenLimitExceededError as error:
        logger.warning(
            "API request rejected by the token limiter."
        )

        raise HTTPException(
            status_code=413,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        logger.error(
            "Email workflow failed during LLM processing."
        )

        raise HTTPException(
            status_code=502,
            detail=str(error),
        ) from error

    except ValueError as error:
        logger.error(
            "Email workflow configuration error."
        )

        raise HTTPException(
            status_code=503,
            detail="The email processing service is not configured correctly.",
        ) from error

    except Exception as error:
        logger.exception(
            "Unexpected error while processing API request."
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the email.",
        ) from error
