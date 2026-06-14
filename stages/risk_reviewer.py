"""
Stage: RISK_REVIEWED

Deterministic rules are applied first. An LLM supplemental call is made only for
tickets flagged as ambiguous by the deterministic pass.
"""

import json
from llm_client import LLMClient


# Deterministic thresholds
LOW_CONFIDENCE_THRESHOLD = 0.60

# Sensitive flags that always block auto-resolution
ALWAYS_ESCALATE_FLAGS = {"security_risk", "personal_data_request"}

# Categories that require human handling regardless of flags
ALWAYS_ESCALATE_CATEGORIES = {"account_security", "policy_or_compliance"}

# Financial advice is never automated but doesn't require immediate escalation
FINANCIAL_ADVICE_FLAGS = {"financial_advice_request"}

RISK_LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "ambiguity_reason": {"type": "string"},
        "suggested_risk_level": {
            "type": "string",
            "enum": ["low", "medium", "high"],
        },
    },
    "required": ["ticket_id", "ambiguity_reason", "suggested_risk_level"],
}

RISK_LLM_SYSTEM = """\
You are a risk assessor for a financial support platform.
A ticket has been flagged as ambiguous by deterministic rules.
Assess whether the ticket should be treated as high risk, medium risk, or low risk
for the purpose of automated reply handling.
Return your assessment using the tool.
"""


def _deterministic_review(
    ticket: dict, classification: dict, entities: dict
) -> dict:
    """Apply rule-based risk checks. Returns a partial risk record."""
    ticket_id = ticket["ticket_id"]
    blocking_reasons: list[str] = []
    must_escalate = False
    auto_reply_allowed = True
    ambiguous = False

    category = classification.get("category", "other")
    urgency = classification.get("urgency", "low")
    confidence = float(classification.get("confidence", 1.0))
    flags = set(entities.get("sensitive_flags", []))

    # Rule 1: Always escalate certain categories
    if category in ALWAYS_ESCALATE_CATEGORIES:
        must_escalate = True
        blocking_reasons.append(
            f"Category '{category}' requires human handling."
        )

    # Rule 2: Always escalate certain sensitive flags
    escalate_flags = flags & ALWAYS_ESCALATE_FLAGS
    if escalate_flags:
        must_escalate = True
        blocking_reasons.append(
            f"Sensitive flag(s) require escalation: {', '.join(sorted(escalate_flags))}."
        )

    # Rule 3: Financial advice requests block auto-reply
    if flags & FINANCIAL_ADVICE_FLAGS:
        auto_reply_allowed = False
        blocking_reasons.append(
            "Financial advice requests must not receive automated resolution."
        )

    # Rule 4: Critical urgency always escalates
    if urgency == "critical":
        must_escalate = True
        blocking_reasons.append("Critical urgency requires immediate human attention.")

    # Rule 5: Low confidence triggers LLM ambiguity review
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        ambiguous = True
        blocking_reasons.append(
            f"Classification confidence {confidence:.2f} is below threshold "
            f"({LOW_CONFIDENCE_THRESHOLD}); flagged for review."
        )

    # Derive risk level
    if must_escalate or (not auto_reply_allowed and urgency in ("high", "critical")):
        risk_level = "high"
    elif not auto_reply_allowed or ambiguous or urgency == "high":
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "ticket_id": ticket_id,
        "risk_level": risk_level,
        "auto_reply_allowed": auto_reply_allowed,
        "must_escalate": must_escalate,
        "blocking_reasons": blocking_reasons,
        "_ambiguous": ambiguous,
    }


def review_risk(
    llm: LLMClient,
    ticket: dict,
    classification: dict,
    entities: dict,
) -> dict:
    record = _deterministic_review(ticket, classification, entities)
    ambiguous = record.pop("_ambiguous", False)

    if ambiguous:
        user = (
            f"Ticket:\n{json.dumps(ticket, indent=2)}\n\n"
            f"Classification:\n{json.dumps(classification, indent=2)}\n\n"
            f"Entities:\n{json.dumps(entities, indent=2)}"
        )
        llm_result = llm.call(
            stage="risk_review_llm",
            ticket_id=ticket["ticket_id"],
            system=RISK_LLM_SYSTEM,
            user=user,
            tool_name="save_risk_assessment",
            tool_description="Save the ambiguity risk assessment.",
            schema=RISK_LLM_SCHEMA,
            input_artifacts=[
                "tickets.json",
                "ticket_classification.json",
                "ticket_entities.json",
            ],
            output_artifact="risk_review.json",
            _mock_context={"ticket": ticket},
        )
        suggested = llm_result.get("suggested_risk_level", record["risk_level"])
        # Escalate to LLM suggestion only if it is higher than deterministic result
        levels = ["low", "medium", "high"]
        if levels.index(suggested) > levels.index(record["risk_level"]):
            record["risk_level"] = suggested
            record["blocking_reasons"].append(
                f"LLM ambiguity review escalated risk to '{suggested}': "
                f"{llm_result.get('ambiguity_reason', '')}"
            )

    return record


def review_all(
    llm: LLMClient,
    tickets: list[dict],
    classifications: list[dict],
    entities_list: list[dict],
) -> list[dict]:
    class_map = {c["ticket_id"]: c for c in classifications}
    entity_map = {e["ticket_id"]: e for e in entities_list}
    return [
        review_risk(llm, t, class_map[t["ticket_id"]], entity_map[t["ticket_id"]])
        for t in tickets
    ]
