"""
Stage: INPUTS_LOADED → POLICY_NORMALISED → TICKETS_PARSED

Reads tickets.json and (optionally) policy.md from disk.
Returns raw dicts; does not call the LLM.
"""

import json
from pathlib import Path


REQUIRED_TICKET_FIELDS = {"ticket_id", "customer_message"}


def load_tickets(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Ticket file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("tickets.json must contain a JSON array.")
    for i, ticket in enumerate(data):
        missing = REQUIRED_TICKET_FIELDS - set(ticket.keys())
        if missing:
            raise ValueError(f"Ticket at index {i} is missing fields: {missing}")
    return data


def load_policy(path: str | Path) -> str:
    """Return policy text, or empty string if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def normalise_policy(raw: str) -> str:
    """Strip markdown headings and collapse whitespace for injection into prompts."""
    if not raw:
        return ""
    lines = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()
        if stripped:
            lines.append(stripped)
    return "\n".join(lines)
