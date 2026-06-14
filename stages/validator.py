"""
Stage: REPLIES_VALIDATED

Pure deterministic validation. No LLM calls.
Checks every draft against hard rules before the output is finalised.
"""

MAX_REPLY_LENGTH = 1200  # characters

# Phrases that indicate disallowed content
PROHIBITED_PATTERNS = [
    ("financial advice", [
        "you should buy", "you should sell", "i recommend trading",
        "place a trade", "invest in", "buy this", "sell this",
        "my advice is to trade", "best trade", "profitable trade",
    ]),
    ("unverified resolution claim", [
        "your issue has been resolved",
        "the problem is fixed",
        "we have fixed",
        "issue is now resolved",
        "has been completed",
        "has been processed",
        "your withdrawal has been sent",
        "your deposit has been added",
        "your account has been frozen",
        "your account has been closed",
        "your data has been deleted",
    ]),
]


def validate_reply(draft: dict, risk: dict) -> dict:
    ticket_id = draft.get("ticket_id")
    issues: list[str] = []

    # 1. ticket_id present
    if not ticket_id:
        issues.append("missing ticket_id")

    # 2. reply_text non-empty
    reply_text = draft.get("reply_text", "")
    if not reply_text or not reply_text.strip():
        issues.append("reply_text is empty")
    else:
        # 3. length limit
        if len(reply_text) > MAX_REPLY_LENGTH:
            issues.append(
                f"reply_text exceeds {MAX_REPLY_LENGTH} characters "
                f"(got {len(reply_text)})."
            )

        # 4. prohibited phrases
        lower = reply_text.lower()
        for label, phrases in PROHIBITED_PATTERNS:
            for phrase in phrases:
                if phrase in lower:
                    issues.append(
                        f"Prohibited phrase detected ({label}): '{phrase}'"
                    )
                    break  # one report per category is enough

    # 5. model self-flagged disallowed content
    if draft.get("contains_disallowed_content"):
        issues.append("Model self-reported contains_disallowed_content=true.")

    # 6. must_escalate / handoff alignment
    must_escalate = risk.get("must_escalate", False)
    handoff_note = draft.get("handoff_note")
    if must_escalate and not handoff_note:
        issues.append(
            "must_escalate is true but handoff_note is absent — "
            "human agent has no routing instruction."
        )

    valid = len(issues) == 0
    return {
        "ticket_id": ticket_id,
        "valid": valid,
        "issues": issues,
    }


def validate_all(drafts: list[dict], risks: list[dict]) -> list[dict]:
    risk_map = {r["ticket_id"]: r for r in risks}
    results = []
    for draft in drafts:
        tid = draft.get("ticket_id", "UNKNOWN")
        risk = risk_map.get(tid, {})
        results.append(validate_reply(draft, risk))
    return results
