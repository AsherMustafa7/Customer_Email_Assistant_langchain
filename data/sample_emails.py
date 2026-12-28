
from models.schemas import CustomerEmail


SAMPLE_EMAILS: list[CustomerEmail] = [
    CustomerEmail(
        sender_name="Anita",
        subject="Charged twice for my order",
        body=(
            "I was charged twice for order 4821. "
            "Please fix this today, I need the money back."
        ),
    ),
    CustomerEmail(
        sender_name="Rahul",
        subject="Love the new dashboard",
        body=(
            "The new dashboard is great. "
            "Could you add dark mode?"
        ),
    ),
    CustomerEmail(
        sender_name="Priya",
        subject="Unable to access my account",
        body=(
            "I have been trying to log into my account since "
            "yesterday, but the application keeps showing an "
            "unexpected error. Please help."
        ),
    ),
    CustomerEmail(
        sender_name="Karan",
        subject="Request for a refund",
        body=(
            "I purchased the premium plan last week, but "
            "the service is not working as expected. "
            "I would like to request a refund."
        ),
    ),
    CustomerEmail(
        sender_name="Meera",
        subject="Question about your services",
        body=(
            "Could you please explain what features are "
            "included in your basic subscription?"
        ),
    ),
]
