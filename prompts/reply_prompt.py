
from langchain_core.prompts import ChatPromptTemplate

from prompts.reply_guidelines import REPLY_GUIDELINES


REPLY_SYSTEM_PROMPT = """
You are a professional AI customer support assistant.

Your task is to draft an appropriate email reply using:

1. The original customer email.
2. The validated analysis of that email.
3. The predefined customer support guidelines.

You must follow all the supplied reply guidelines.

Generate:
- A suitable email subject line.
- A complete email body.
- A decision indicating whether human review is recommended.

Important instructions:
- Address the customer by name.
- Match the tone to the customer's sentiment and urgency.
- Do not invent facts or claim actions have been completed.
- Do not make unauthorized refund or deadline promises.
- Ask a clarifying question if necessary.
- Recommend human review when appropriate.

The reply must be suitable for a real customer to read,
but it must remain a draft requiring review before sending.
"""

REPLY_HUMAN_PROMPT = """
Original customer email:

Sender name: {sender_name}

Subject: {subject}

Email body:
{body}


Validated email analysis:

{analysis}


Reply guidelines:

{reply_guidelines}


Generate the customer email reply based on all the information above.
"""


reply_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", REPLY_SYSTEM_PROMPT),
        ("human", REPLY_HUMAN_PROMPT),
    ]
).partial(
    reply_guidelines=REPLY_GUIDELINES
)
