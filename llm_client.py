"""
LLM abstraction layer.

All stages call `LLMClient.call()`. Every call is logged to llm_calls.jsonl.
Set mock=True (or ANTHROPIC_MOCK=1) to run without an API key.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MOCK_RESPONSES: dict[str, Any] = {
    "classification": {
        "ticket_id": "__TICKET_ID__",
        "category": "other",
        "urgency": "low",
        "requires_human": False,
        "short_reason": "Mock classification for pipeline testing.",
        "confidence": 0.75,
    },
    "entity_extraction": {
        "ticket_id": "__TICKET_ID__",
        "customer_intent": "Customer is requesting assistance.",
        "mentioned_product_or_area": None,
        "time_reference": None,
        "requested_action": "Provide information and assistance.",
        "sensitive_flags": ["none"],
    },
    "risk_review_llm": {
        "ticket_id": "__TICKET_ID__",
        "ambiguity_reason": "Mock review — no specific ambiguity detected.",
        "suggested_risk_level": "low",
    },
    "reply_draft": {
        "ticket_id": "__TICKET_ID__",
        "reply_text": (
            "Thank you for reaching out. We have received your message and our team "
            "is reviewing it. A support agent will follow up with you shortly."
        ),
        "tone": "professional",
        "contains_disallowed_content": False,
        "handoff_note": None,
    },
    "reply_reviewer": {
        "ticket_id": "__TICKET_ID__",
        "is_helpful": True,
        "is_policy_consistent": True,
        "is_aligned_with_risk": True,
        "reviewer_notes": "Mock review — reply appears adequate.",
    },
    "batch_summary": {
        "summary_markdown": (
            "# Triage Summary (Mock)\n\nThis is a mock triage summary generated without an LLM."
        ),
    },
}


def _keyword_classification(ticket: dict) -> dict:
    msg = ticket.get("customer_message", "").lower()
    if any(w in msg for w in ["withdrawal", "deposit", "payment", "balance", "transfer", "refund"]):
        category, urgency = "payment_issue", "medium"
    elif any(w in msg for w in ["login", "freeze", "hack", "compromised", "suspicious", "someone logged", "country"]):
        category, urgency = "account_security", "high"
    elif any(w in msg for w in ["verification", "verify", "upload", "id", "document", "failed"]):
        category, urgency = "verification_issue", "medium"
    elif any(w in msg for w in ["close", "delete", "cancel", "personal data", "gdpr"]):
        category, urgency = "account_management", "low"
    elif any(w in msg for w in ["trade", "invest", "advice", "profit", "loss", "recover", "which"]):
        category, urgency = "product_question", "low"
    else:
        category, urgency = "other", "low"

    requires_human = urgency in ("high", "critical") or category in ("account_security", "account_management")
    return {
        "ticket_id": ticket["ticket_id"],
        "category": category,
        "urgency": urgency,
        "requires_human": requires_human,
        "short_reason": f"Mock: detected '{category}' keywords in message.",
        "confidence": 0.80,
    }


def _keyword_entities(ticket: dict, classification: dict) -> dict:
    msg = ticket.get("customer_message", "")
    sensitive_flags: list[str] = []

    msg_lower = msg.lower()
    if any(w in msg_lower for w in ["trade", "invest", "advice", "which", "recover my losses"]):
        sensitive_flags.append("financial_advice_request")
    if any(w in msg_lower for w in ["delete", "personal data", "gdpr", "privacy"]):
        sensitive_flags.append("personal_data_request")
    if any(w in msg_lower for w in ["freeze", "hack", "someone logged", "suspicious", "compromised"]):
        sensitive_flags.append("security_risk")
    if any(w in msg_lower for w in ["complaint", "frustrated", "unacceptable", "terrible"]):
        sensitive_flags.append("complaint")
    if not sensitive_flags:
        sensitive_flags.append("none")

    time_keywords = ["today", "morning", "days ago", "yesterday", "this week", "hours ago"]
    time_ref = next((w for w in time_keywords if w in msg_lower), None)

    return {
        "ticket_id": ticket["ticket_id"],
        "customer_intent": msg[:120].strip(),
        "mentioned_product_or_area": classification.get("category", "other").replace("_", " "),
        "time_reference": time_ref,
        "requested_action": "Requires human review (mock extraction).",
        "sensitive_flags": sensitive_flags,
    }


def _mock_reply(ticket: dict, risk: dict) -> dict:
    must_escalate = risk.get("must_escalate", False)
    if must_escalate:
        reply = (
            "Thank you for contacting us. Your request requires attention from our "
            "specialist team. A team member will reach out to you directly to assist "
            "further. We apologise for any inconvenience caused."
        )
        handoff = "Escalate to specialist team — automated resolution blocked."
    else:
        reply = (
            "Thank you for reaching out. We have received your message and our support "
            "team is currently reviewing it. We will follow up with you as soon as "
            "possible. Please do not hesitate to contact us if you have further questions."
        )
        handoff = None
    return {
        "ticket_id": ticket["ticket_id"],
        "reply_text": reply,
        "tone": "professional",
        "contains_disallowed_content": False,
        "handoff_note": handoff,
    }


class LLMClient:
    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        mock: bool = False,
        log_file: str = "llm_calls.jsonl",
    ):
        self.model = model
        self.mock = mock or os.getenv("ANTHROPIC_MOCK", "").lower() in ("1", "true", "yes")
        self.log_file = Path(log_file)

        if not self.mock:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY is not set. "
                    "Export it or run with --mock to use mock mode."
                )
            import anthropic  # lazy import so mock mode works without the package
            self.client = anthropic.Anthropic(api_key=api_key)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def call(
        self,
        *,
        stage: str,
        ticket_id: str | None,
        system: str,
        user: str,
        tool_name: str,
        tool_description: str,
        schema: dict,
        input_artifacts: list[str],
        output_artifact: str,
        # optional extra context for mock mode
        _mock_context: dict | None = None,
    ) -> dict:
        timestamp = datetime.now(timezone.utc).isoformat()
        status = "success"
        result: dict

        try:
            if self.mock:
                result = self._mock_response(
                    stage=stage,
                    ticket_id=ticket_id,
                    schema=schema,
                    context=_mock_context or {},
                )
            else:
                result = self._live_call(
                    system=system,
                    user=user,
                    tool_name=tool_name,
                    tool_description=tool_description,
                    schema=schema,
                )
        except Exception as exc:
            status = "error"
            self._log(
                {
                    "stage": stage,
                    "ticket_id": ticket_id,
                    "timestamp": timestamp,
                    "provider": "anthropic",
                    "model": self.model,
                    "input_artifacts": input_artifacts,
                    "output_artifact": output_artifact,
                    "status": status,
                    "error": str(exc),
                }
            )
            raise

        self._log(
            {
                "stage": stage,
                "ticket_id": ticket_id,
                "timestamp": timestamp,
                "provider": "anthropic",
                "model": self.model,
                "input_artifacts": input_artifacts,
                "output_artifact": output_artifact,
                "status": status,
            }
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _live_call(
        self,
        system: str,
        user: str,
        tool_name: str,
        tool_description: str,
        schema: dict,
    ) -> dict:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[
                {
                    "name": tool_name,
                    "description": tool_description,
                    "input_schema": schema,
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
        )
        for block in response.content:
            if block.type == "tool_use":
                return dict(block.input)
        raise ValueError(f"No tool_use block in response for tool '{tool_name}'")

    def _mock_response(
        self, stage: str, ticket_id: str | None, schema: dict, context: dict
    ) -> dict:
        ticket = context.get("ticket")
        classification = context.get("classification")
        risk = context.get("risk")

        if stage == "classification" and ticket:
            r = _keyword_classification(ticket)
        elif stage == "entity_extraction" and ticket and classification:
            r = _keyword_entities(ticket, classification)
        elif stage == "reply_draft" and ticket and risk:
            r = _mock_reply(ticket, risk)
        elif stage in MOCK_RESPONSES:
            r = dict(MOCK_RESPONSES[stage])
            if ticket_id:
                r["ticket_id"] = ticket_id
        else:
            r = {"ticket_id": ticket_id}

        return r

    def _log(self, entry: dict) -> None:
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
