"""
Stage: TICKETS_CLASSIFIED

One LLM call per ticket. Returns a list of classification dicts.
Adds a `confidence` field for downstream fallback routing.
"""

from llm_client import LLMClient


CATEGORY_VALUES = [
    "payment_issue",
    "account_security",
    "verification_issue",
    "account_management",
    "product_question",
    "policy_or_compliance",
    "other",
]

URGENCY_VALUES = ["low", "medium", "high", "critical"]

CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "category": {"type": "string", "enum": CATEGORY_VALUES},
        "urgency": {"type": "string", "enum": URGENCY_VALUES},
        "requires_human": {"type": "boolean"},
        "short_reason": {"type": "string"},
        "confidence": {
            "type": "number",
            "description": "Model confidence 0.0–1.0 in this classification.",
        },
    },
    "required": ["ticket_id", "category", "urgency", "requires_human", "short_reason", "confidence"],
}

SYSTEM_PROMPT = """\
You are a support ticket classifier for a financial services platform.
Classify the ticket provided by the user into exactly one category and urgency level.
Use the tool to save your result. Do not include any commentary outside the tool call.

Categories:
- payment_issue: deposits, withdrawals, balance discrepancies, failed transactions
- account_security: suspicious logins, compromised accounts, fraud concerns
- verification_issue: KYC/ID upload failures, document rejection
- account_management: account closure, data deletion, profile changes
- product_question: general product or feature enquiries
- policy_or_compliance: regulatory, legal, or policy questions
- other: anything that does not fit the above

Urgency:
- critical: active fraud, account locked out, immediate financial loss
- high: security risk, blocked account, time-sensitive issue
- medium: delayed service, functional failure
- low: information request, minor inconvenience

Set requires_human=true for any security, escalation, or data-privacy ticket.
Set confidence to how certain you are (0.0–1.0).
"""


def classify_ticket(llm: LLMClient, ticket: dict, policy_text: str = "") -> dict:
    user_parts = [f"Ticket:\n{_format_ticket(ticket)}"]
    input_artifacts = ["tickets.json"]

    if policy_text:
        user_parts.append(f"Policy:\n{policy_text}")
        input_artifacts.append("policy.md")

    result = llm.call(
        stage="classification",
        ticket_id=ticket["ticket_id"],
        system=SYSTEM_PROMPT,
        user="\n\n".join(user_parts),
        tool_name="save_classification",
        tool_description="Save the ticket classification result.",
        schema=CLASSIFICATION_SCHEMA,
        input_artifacts=input_artifacts,
        output_artifact="ticket_classification.json",
        _mock_context={"ticket": ticket},
    )
    # Ensure ticket_id is always set correctly
    result["ticket_id"] = ticket["ticket_id"]
    return result


def classify_all(llm: LLMClient, tickets: list[dict], policy_text: str = "") -> list[dict]:
    return [classify_ticket(llm, t, policy_text) for t in tickets]


def _format_ticket(ticket: dict) -> str:
    parts = [
        f"ID: {ticket.get('ticket_id')}",
        f"Channel: {ticket.get('channel', 'unknown')}",
        f"Language: {ticket.get('language', 'en')}",
        f"Created: {ticket.get('created_at', 'unknown')}",
        f"Message: {ticket.get('customer_message', '')}",
    ]
    return "\n".join(parts)
