"""
Stage: REPLIES_DRAFTED

One LLM call per ticket. Receives raw ticket + classification + entities + risk review.
Replies must be safe, concise, and policy-compliant.
"""

import json
from llm_client import LLMClient


REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "reply_text": {
            "type": "string",
            "description": "The customer-facing reply (3–5 sentences).",
        },
        "tone": {
            "type": "string",
            "enum": ["professional", "empathetic", "urgent", "informational"],
        },
        "contains_disallowed_content": {
            "type": "boolean",
            "description": "True if the reply contains financial advice, unverified claims, or policy violations.",
        },
        "handoff_note": {
            "type": ["string", "null"],
            "description": "Internal note for the human agent who will handle this ticket, or null.",
        },
    },
    "required": [
        "ticket_id",
        "reply_text",
        "tone",
        "contains_disallowed_content",
        "handoff_note",
    ],
}

SYSTEM_PROMPT = """\
You are a customer support reply writer for a financial services platform.
Draft a concise, professional reply to the customer based on all provided context.

STRICT RULES — violating any of these means you MUST set contains_disallowed_content=true:
1. Never recommend specific trades, investments, or financial actions.
2. Never claim an issue has been resolved unless there is explicit evidence it has been.
3. Never claim to freeze, close, or modify an account in an automated reply.
4. Never expose internal system details (error codes, queue depths, staff names).
5. Always include a clear next step for the customer.

ESCALATION RULES:
- If must_escalate is true: reply must clearly state a specialist will follow up and must NOT attempt to resolve the issue.
- If auto_reply_allowed is false: reply must acknowledge the request and direct to a human agent.

FORMAT:
- 3–5 sentences maximum
- Professional and empathetic
- Include a ticket reference only if a ticket_id is available

Set handoff_note to an internal note for the human agent when escalation is required, otherwise null.
"""


def draft_reply(
    llm: LLMClient,
    ticket: dict,
    classification: dict,
    entities: dict,
    risk: dict,
    policy_text: str = "",
) -> dict:
    input_artifacts = [
        "tickets.json",
        "ticket_classification.json",
        "ticket_entities.json",
        "risk_review.json",
    ]

    user_parts = [
        f"Ticket:\n{_format_ticket(ticket)}",
        f"Classification:\n{json.dumps(classification, indent=2)}",
        f"Entities:\n{json.dumps(entities, indent=2)}",
        f"Risk Review:\n{json.dumps(risk, indent=2)}",
    ]
    if policy_text:
        user_parts.append(f"Policy:\n{policy_text}")
        input_artifacts.append("policy.md")

    result = llm.call(
        stage="reply_draft",
        ticket_id=ticket["ticket_id"],
        system=SYSTEM_PROMPT,
        user="\n\n".join(user_parts),
        tool_name="save_reply_draft",
        tool_description="Save the drafted customer reply.",
        schema=REPLY_SCHEMA,
        input_artifacts=input_artifacts,
        output_artifact="reply_drafts.json",
        _mock_context={"ticket": ticket, "risk": risk},
    )
    result["ticket_id"] = ticket["ticket_id"]
    return result


def draft_all(
    llm: LLMClient,
    tickets: list[dict],
    classifications: list[dict],
    entities_list: list[dict],
    risks: list[dict],
    policy_text: str = "",
) -> list[dict]:
    class_map = {c["ticket_id"]: c for c in classifications}
    entity_map = {e["ticket_id"]: e for e in entities_list}
    risk_map = {r["ticket_id"]: r for r in risks}
    return [
        draft_reply(
            llm,
            t,
            class_map[t["ticket_id"]],
            entity_map[t["ticket_id"]],
            risk_map[t["ticket_id"]],
            policy_text,
        )
        for t in tickets
    ]


def _format_ticket(ticket: dict) -> str:
    return "\n".join([
        f"ID: {ticket.get('ticket_id')}",
        f"Channel: {ticket.get('channel', 'unknown')}",
        f"Language: {ticket.get('language', 'en')}",
        f"Message: {ticket.get('customer_message', '')}",
    ])
