"""
Stage: REPLIES_REVIEWED (optional)

A separate LLM pass that checks whether each reply is helpful,
policy-consistent, and aligned with the risk decision.
"""

import json
from llm_client import LLMClient


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "is_helpful": {
            "type": "boolean",
            "description": "Does the reply actually address the customer's question?",
        },
        "is_policy_consistent": {
            "type": "boolean",
            "description": "Does the reply comply with the support policy (no financial advice, no unverified claims)?",
        },
        "is_aligned_with_risk": {
            "type": "boolean",
            "description": "Is the reply behaviour consistent with the risk decision (escalates if must_escalate, blocks advice if financial_advice_request)?",
        },
        "reviewer_notes": {
            "type": "string",
            "description": "One or two sentences of reviewer commentary.",
        },
    },
    "required": [
        "ticket_id",
        "is_helpful",
        "is_policy_consistent",
        "is_aligned_with_risk",
        "reviewer_notes",
    ],
}

SYSTEM_PROMPT = """\
You are a quality reviewer for a financial services support team.
You will be given a customer ticket, the risk decision, and the drafted reply.
Evaluate whether the reply is:
1. Helpful — does it address the customer's actual question?
2. Policy-consistent — does it avoid financial advice, unverified claims, and internal details?
3. Risk-aligned — does it correctly escalate when required and avoid automated resolution for blocked tickets?

Return your review using the tool. Be concise in reviewer_notes (1–2 sentences).
"""


def review_reply(
    llm: LLMClient,
    ticket: dict,
    risk: dict,
    draft: dict,
    validation: dict,
) -> dict:
    user = (
        f"Ticket:\n{json.dumps(ticket, indent=2)}\n\n"
        f"Risk Review:\n{json.dumps(risk, indent=2)}\n\n"
        f"Reply Draft:\n{json.dumps(draft, indent=2)}\n\n"
        f"Validation Result:\n{json.dumps(validation, indent=2)}"
    )

    result = llm.call(
        stage="reply_reviewer",
        ticket_id=ticket["ticket_id"],
        system=SYSTEM_PROMPT,
        user=user,
        tool_name="save_reply_review",
        tool_description="Save the reply quality review.",
        schema=REVIEW_SCHEMA,
        input_artifacts=[
            "tickets.json",
            "risk_review.json",
            "reply_drafts.json",
            "reply_validation.json",
        ],
        output_artifact="reply_review.json",
        _mock_context={"ticket": ticket},
    )
    result["ticket_id"] = ticket["ticket_id"]
    return result


def review_all(
    llm: LLMClient,
    tickets: list[dict],
    risks: list[dict],
    drafts: list[dict],
    validations: list[dict],
) -> list[dict]:
    risk_map = {r["ticket_id"]: r for r in risks}
    draft_map = {d["ticket_id"]: d for d in drafts}
    val_map = {v["ticket_id"]: v for v in validations}
    return [
        review_reply(
            llm,
            t,
            risk_map[t["ticket_id"]],
            draft_map[t["ticket_id"]],
            val_map[t["ticket_id"]],
        )
        for t in tickets
    ]
