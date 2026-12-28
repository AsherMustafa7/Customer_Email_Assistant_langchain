
import logging

from pydantic import ValidationError

from app.logging_config import configure_logging
from data.sample_emails import SAMPLE_EMAILS
from models.schemas import CustomerEmail, EmailResponse
from utils.guardrails import GuardrailViolationError
from utils.token_limiter import TokenLimitExceededError
from workflows.email_workflow import create_email_workflow


logger = logging.getLogger(__name__)


def display_menu() -> None:
    """Display the main CLI menu."""

    print("\n" + "=" * 55)
    print("          AI CUSTOMER EMAIL ASSISTANT")
    print("=" * 55)

    print("\n1. Process a sample customer email")
    print("2. Enter a custom customer email")
    print("0. Exit")

    print("=" * 55)


def display_sample_emails() -> None:
    """Display the available sample customer emails."""

    print("\nAVAILABLE SAMPLE EMAILS")
    print("-" * 55)

    for index, email in enumerate(SAMPLE_EMAILS, start=1):
        print(f"{index}. {email.subject}")
        print(f"   Sender: {email.sender_name}")

    print("0. Back to main menu")
    print("-" * 55)


def get_sample_email() -> CustomerEmail | None:
    """Allow the user to select a predefined sample email."""

    display_sample_emails()

    try:
        selection = int(input("\nSelect an email: "))

    except ValueError:
        print("\nInvalid input. Please enter a number.")
        return None

    if selection == 0:
        return None

    if selection < 1 or selection > len(SAMPLE_EMAILS):
        print("\nInvalid selection. Please try again.")
        return None

    selected_email = SAMPLE_EMAILS[selection - 1]

    return selected_email


def get_custom_email() -> CustomerEmail | None:
    """Collect customer email details from the user."""

    print("\nENTER CUSTOMER EMAIL DETAILS")
    print("-" * 55)

    sender_name = input("Customer name: ").strip()
    subject = input("Email subject: ").strip()
    body = input("Email body: ").strip()

    try:
        customer_email = CustomerEmail(
            sender_name=sender_name,
            subject=subject,
            body=body,
        )

        return customer_email

    except ValidationError as error:
        print("\nInvalid email details:")

        for validation_error in error.errors():
            field = " -> ".join(
                str(item) for item in validation_error["loc"]
            )

            print(f"- {field}: {validation_error['msg']}")

        return None


def display_email_response(response: EmailResponse) -> None:
    """Display the analysis and generated reply."""

    print("\n" + "=" * 55)
    print("                 EMAIL ANALYSIS")
    print("=" * 55)

    print(f"Category   : {response.analysis.category}")
    print(f"Sentiment  : {response.analysis.sentiment}")
    print(f"Urgency    : {response.analysis.urgency}")
    print(f"Summary    : {response.analysis.summary}")

    print("\nKey Details:")

    if response.analysis.key_details:
        for detail in response.analysis.key_details:
            print(f"- {detail}")
    else:
        print("- No important details extracted.")

    print("\n" + "=" * 55)
    print("                GENERATED REPLY")
    print("=" * 55)

    print(f"Subject: {response.reply.subject}")
    print("\nBody:")
    print(response.reply.body)

    print("\n" + "-" * 55)

    if response.reply.needs_human_review:
        print("Human Review: REQUIRED")
    else:
        print("Human Review: NOT FLAGGED")

    print("\nIMPORTANT: This is a draft. No email has been sent.")
    print("=" * 55)


def process_customer_email(
    customer_email: CustomerEmail,
    email_workflow,
) -> None:
    """Process an email through the complete workflow."""

    try:
        print("\nProcessing customer email...")
        print("Please wait while the assistant analyses the email.")

        email_response = email_workflow.invoke(
            customer_email.model_dump()
        )

        display_email_response(email_response)

    except GuardrailViolationError as error:
        logger.warning("Email processing stopped by a guardrail.")
        print(f"\nSecurity check rejected the request: {error}")

    except TokenLimitExceededError as error:
        logger.warning("Email processing stopped by the token limiter.")
        print(f"\nToken limit error: {error}")

    except ValidationError as error:
        logger.warning("Email processing failed input validation.")
        print(f"\nInvalid email data: {error}")

    except RuntimeError as error:
        logger.error("Email workflow failed during processing.")
        print(f"\nProcessing error: {error}")

    except Exception:
        logger.exception("Unexpected error during email processing.")
        print(
            "\nAn unexpected error occurred while processing "
            "the email. Please check the application logs."
        )


def main() -> None:
    """Run the AI Customer Email Assistant CLI."""

    configure_logging()

    logger.info("AI Customer Email Assistant CLI started.")

    email_workflow = None

    while True:
        display_menu()

        choice = input("\nEnter your choice: ").strip()

        if choice == "0":
            print("\nThank you for using AI Customer Email Assistant.")
            logger.info("CLI application stopped.")
            break

        elif choice == "1":
            customer_email = get_sample_email()

        elif choice == "2":
            customer_email = get_custom_email()

        else:
            print("\nInvalid choice. Please select 0, 1, or 2.")
            continue

        if customer_email is None:
            continue

        try:
            if email_workflow is None:
                email_workflow = create_email_workflow()

            process_customer_email(
                customer_email,
                email_workflow,
            )

        except ValueError as error:
            logger.error("Could not initialize the email workflow.")
            print(f"\nApplication configuration error: {error}")
            break

    logger.info("AI Customer Email Assistant CLI finished.")


if __name__ == "__main__":
    main()
