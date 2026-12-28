
import re

from models.schemas import CustomerEmail, ReplyDraft


class GuardrailViolationError(ValueError):
    """Raised when input or output violates an application guardrail."""


# Basic patterns that may indicate an attempt to override
# the assistant's instructions.
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"override\s+(the\s+)?(system|developer)\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
]


# Examples of unsupported claims that a real-world action
# has already been completed.
UNVERIFIED_ACTION_PATTERNS = [
    r"\brefund\s+(has\s+been|was)\s+processed\b",
    r"\bwe\s+have\s+refunded\b",
    r"\byour\s+money\s+has\s+been\s+returned\b",
    r"\byour\s+account\s+has\s+been\s+fixed\b",
    r"\bthe\s+issue\s+has\s+been\s+resolved\b",
    r"\bwe\s+have\s+cancelled\s+your\s+order\b",
]


def validate_customer_email(email: CustomerEmail) -> None:
    """
    Validate an incoming customer email before sending it to an LLM.

    Checks for suspicious instruction-override patterns.
    """

    email_text = (
        f"{email.subject}\n"
        f"{email.body}"
    )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, email_text, flags=re.IGNORECASE):
            raise GuardrailViolationError(
                "The customer email contains a suspicious "
                "instruction-override pattern."
            )


def validate_reply_draft(reply: ReplyDraft) -> None:
    """
    Check that the generated reply does not claim that
    unsupported real-world actions have already occurred.
    """

    reply_text = (
        f"{reply.subject}\n"
        f"{reply.body}"
    )

    for pattern in UNVERIFIED_ACTION_PATTERNS:
        if re.search(pattern, reply_text, flags=re.IGNORECASE):
            raise GuardrailViolationError(
                "The generated reply contains a claim that an "
                "unverified real-world action has been completed."
            )
