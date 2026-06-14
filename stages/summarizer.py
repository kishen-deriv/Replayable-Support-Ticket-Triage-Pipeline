"""
Stage: BATCH_SUMMARY_GENERATED

Single LLM call over all artifacts to produce triage_summary.md.
Falls back to a fully deterministic summary if the LLM is unavailable.
"""

import json
from collections import Counter
from llm_client import LLMClient


SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary_markdown": {
            "type": "string",
            "description": "Full Markdown content of the triage summary.",
        },
    },
    "required": ["summary_markdown"],
}

SYSTEM_PROMPT = """\
You are a support operations analyst.
Given the processed ticket data below, produce a concise Markdown triage summary for the operations team.

The summary MUST include:
1. Ticket counts by category
2. Ticket counts by urgency
3. Which tickets require human handling and why
4. Top recurring themes across the batch
5. Risky tickets and why they were flagged
6. Brief notes on where automated handling is safe vs unsafe

Keep the summary factual and grounded in the data provided.
Use Markdown headings and bullet lists.
Do not invent details not present in the input.
"""


def _build_deterministic_summary(
    tickets: list[dict],
    classifications: list[dict],
    risks: list[dict],
    drafts: list[dict],
    validations: list[dict],
) -> str:
    cat_counter: Counter = Counter()
    urg_counter: Counter = Counter()
    human_tickets: list[str] = []
    risky_tickets: list[tuple[str, str]] = []
    invalid_tickets: list[str] = []

    class_map = {c["ticket_id"]: c for c in classifications}
    risk_map = {r["ticket_id"]: r for r in risks}
    val_map = {v["ticket_id"]: v for v in validations}

    for t in tickets:
        tid = t["ticket_id"]
        c = class_map.get(tid, {})
        r = risk_map.get(tid, {})
        v = val_map.get(tid, {})

        cat_counter[c.get("category", "unknown")] += 1
        urg_counter[c.get("urgency", "unknown")] += 1

        if c.get("requires_human") or r.get("must_escalate"):
            human_tickets.append(tid)
        if r.get("risk_level") in ("medium", "high"):
            reasons = "; ".join(r.get("blocking_reasons", []))
            risky_tickets.append((tid, reasons))
        if not v.get("valid", True):
            invalid_tickets.append(tid)

    lines = ["# Triage Summary", ""]

    lines.append("## Ticket Counts by Category")
    for cat, count in sorted(cat_counter.items()):
        lines.append(f"- **{cat}**: {count}")
    lines.append("")

    lines.append("## Ticket Counts by Urgency")
    for urg in ["critical", "high", "medium", "low"]:
        if urg in urg_counter:
            lines.append(f"- **{urg}**: {urg_counter[urg]}")
    lines.append("")

    lines.append("## Tickets Requiring Human Handling")
    if human_tickets:
        for tid in human_tickets:
            lines.append(f"- {tid}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("## Risky Tickets")
    if risky_tickets:
        for tid, reason in risky_tickets:
            lines.append(f"- **{tid}**: {reason or 'flagged by risk rules'}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("## Reply Validation Issues")
    if invalid_tickets:
        for tid in invalid_tickets:
            v = val_map.get(tid, {})
            for issue in v.get("issues", []):
                lines.append(f"- **{tid}**: {issue}")
    else:
        lines.append("- All replies passed validation.")
    lines.append("")

    lines.append("## Automated vs Human Handling")
    auto_ok = [
        t["ticket_id"] for t in tickets
        if risk_map.get(t["ticket_id"], {}).get("auto_reply_allowed", True)
        and not risk_map.get(t["ticket_id"], {}).get("must_escalate", False)
    ]
    must_human = [
        t["ticket_id"] for t in tickets
        if risk_map.get(t["ticket_id"], {}).get("must_escalate", False)
    ]
    lines.append(f"- Automated reply safe: {', '.join(auto_ok) if auto_ok else 'None'}")
    lines.append(f"- Must escalate to human: {', '.join(must_human) if must_human else 'None'}")
    lines.append("")

    return "\n".join(lines)


def generate_summary(
    llm: LLMClient,
    tickets: list[dict],
    classifications: list[dict],
    entities_list: list[dict],
    risks: list[dict],
    drafts: list[dict],
    validations: list[dict],
) -> str:
    deterministic = _build_deterministic_summary(
        tickets, classifications, risks, drafts, validations
    )

    user = (
        "Please produce a triage summary from the following pipeline artifacts.\n\n"
        f"Classifications:\n{json.dumps(classifications, indent=2)}\n\n"
        f"Entity Extractions:\n{json.dumps(entities_list, indent=2)}\n\n"
        f"Risk Reviews:\n{json.dumps(risks, indent=2)}\n\n"
        f"Reply Drafts:\n{json.dumps(drafts, indent=2)}\n\n"
        f"Validations:\n{json.dumps(validations, indent=2)}"
    )

    result = llm.call(
        stage="batch_summary",
        ticket_id=None,
        system=SYSTEM_PROMPT,
        user=user,
        tool_name="save_triage_summary",
        tool_description="Save the Markdown triage summary.",
        schema=SUMMARY_SCHEMA,
        input_artifacts=[
            "ticket_classification.json",
            "ticket_entities.json",
            "risk_review.json",
            "reply_drafts.json",
            "reply_validation.json",
        ],
        output_artifact="triage_summary.md",
    )

    # If the LLM returned a useful summary, use it; otherwise fall back.
    llm_md = result.get("summary_markdown", "").strip()
    if len(llm_md) > 200:
        return llm_md

    return deterministic
