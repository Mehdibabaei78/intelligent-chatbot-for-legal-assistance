"""Safety and scope responses: urgent danger and non-legal questions."""
from __future__ import annotations

URGENT_TEXT = (
    "This sounds like an urgent safety situation. If you or someone else is in danger, "
    "contact your local emergency services now (for example, 911 in the US, 999 in the UK, or 112 in the EU). "
    "For legal protection, contact a lawyer or a legal aid service as soon as possible. "
    "I cannot help with emergencies."
)

NON_LEGAL_TEXT = (
    "I only answer basic legal questions, such as questions about contracts, criminal law, "
    "intellectual property, family law, employment, property, or other legal topics. "
    "Your question does not look like a legal question, so I cannot help with it. "
    "Please ask a legal question or choose a category."
)


def urgent_response() -> str:
    return URGENT_TEXT


def non_legal_response() -> str:
    return NON_LEGAL_TEXT
