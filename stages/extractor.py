"""
Stage: ENTITIES_EXTRACTED

One LLM call per ticket. Each call receives the raw ticket + Stage 1 classification.
"""

from llm_client import LLMClient


SENSITIVE_FLAG_VALUES = [
    "security_risk",
    "financial_advice_request",
    "personal_data_request",
    "complaint",
    "none",
]

ENTITY_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "customer_intent": {
            "type": "string",
            "description": "One-sentence summary of what the customer wants.",
        },
        "mentioned_product_or_area": {
            "type": ["string", "null"],
            "description": "Product, feature, or platform area mentioned (null if none).",
        },
        "time_reference": {
            "type": ["string", "null"],
            "description": "Any time reference in the message (e.g. '3 days ago', 'this morning').",
        },
        "requested_action": {
            "type": "string",
            "description": "The specific action the customer is requesting.",
        },
        "sensitive_flags": {
            "type": "array",
            "items": {"type": "string", "enum": SENSITIVE_FLAG_VALUES},
            "description": "Flags indicating sensitive content in the ticket.",
        },
    },
    "required": [
        "ticket_id",
        "customer_intent",
        "mentioned_product_or_area",
        "time_reference",
        "requested_action",
        "sensitive_flags",
    ],
}

SYSTEM_PROMPT = """\
You are an entity extractor for a financial services support system.
Extract structured operational signals from the customer ticket.
Use the tool to save your result.

Rules:
- customer_intent: one clear sentence describing what the customer wants
- mentioned_product_or_area: exact product/area name if mentioned, otherwise null
- time_reference: any explicit time expression from the message, otherwise null
- requested_action: the specific action the customer is requesting from the support team
- sensitive_flags: list one or more of:
    security_risk – account compromise, suspicious activity
    financial_advice_request – asking what to trade, invest, or do with money
    personal_data_request – asking to delete or export personal data
    complaint – expressing dissatisfaction
    none – if no sensitive flags apply

Output only via the tool call.
"""


def extract_entities(llm: LLMClient, ticket: dict, classification: dict) -> dict:
    import json

    user = (
        f"Ticket:\n{_format_ticket(ticket)}\n\n"
        f"Stage 1 Classification:\n{json.dumps(classification, indent=2)}"
    )

    result = llm.call(
        stage="entity_extraction",
        ticket_id=ticket["ticket_id"],
        system=SYSTEM_PROMPT,
        user=user,
        tool_name="save_entities",
        tool_description="Save the extracted entity signals from the ticket.",
        schema=ENTITY_SCHEMA,
        input_artifacts=["tickets.json", "ticket_classification.json"],
        output_artifact="ticket_entities.json",
        _mock_context={"ticket": ticket, "classification": classification},
    )
    result["ticket_id"] = ticket["ticket_id"]
    # Guarantee sensitive_flags is always a list
    if not isinstance(result.get("sensitive_flags"), list):
        result["sensitive_flags"] = ["none"]
    return result


def extract_all(
    llm: LLMClient, tickets: list[dict], classifications: list[dict]
) -> list[dict]:
    class_map = {c["ticket_id"]: c for c in classifications}
    return [extract_entities(llm, t, class_map[t["ticket_id"]]) for t in tickets]


def _format_ticket(ticket: dict) -> str:
    parts = [
        f"ID: {ticket.get('ticket_id')}",
        f"Channel: {ticket.get('channel', 'unknown')}",
        f"Language: {ticket.get('language', 'en')}",
        f"Message: {ticket.get('customer_message', '')}",
    ]
    return "\n".join(parts)
