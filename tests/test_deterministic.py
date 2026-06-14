"""
Tests for the deterministic (non-LLM) components:
  - loader parsing and validation
  - policy normalisation
  - risk reviewer rules
  - reply validator rules
"""

import sys
import os
import json
import tempfile
import pytest
from pathlib import Path

# Allow imports from parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from stages.loader import load_tickets, normalise_policy
from stages.risk_reviewer import _deterministic_review
from stages.validator import validate_reply, validate_all


# ── loader ────────────────────────────────────────────────────────────────────

class TestLoadTickets:
    def test_loads_valid_json(self, tmp_path):
        data = [{"ticket_id": "T1", "customer_message": "hello"}]
        p = tmp_path / "t.json"
        p.write_text(json.dumps(data))
        tickets = load_tickets(p)
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == "T1"

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_tickets(tmp_path / "nonexistent.json")

    def test_raises_on_non_array(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text('{"ticket_id": "T1", "customer_message": "x"}')
        with pytest.raises(ValueError, match="array"):
            load_tickets(p)

    def test_raises_on_missing_required_fields(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text('[{"ticket_id": "T1"}]')  # missing customer_message
        with pytest.raises(ValueError, match="missing fields"):
            load_tickets(p)


class TestNormalisePolicy:
    def test_strips_headings(self):
        raw = "# Title\n## Sub\nBody text"
        result = normalise_policy(raw)
        assert "Title" in result
        assert "#" not in result

    def test_empty_input(self):
        assert normalise_policy("") == ""

    def test_collapses_blank_lines(self):
        raw = "Line one\n\n\nLine two"
        result = normalise_policy(raw)
        assert "\n\n" not in result


# ── risk reviewer (deterministic) ────────────────────────────────────────────

def _make_ticket(ticket_id="T1"):
    return {"ticket_id": ticket_id, "customer_message": "test"}


def _make_classification(category="other", urgency="low", confidence=0.9):
    return {
        "ticket_id": "T1",
        "category": category,
        "urgency": urgency,
        "requires_human": False,
        "short_reason": "test",
        "confidence": confidence,
    }


def _make_entities(flags=None):
    return {
        "ticket_id": "T1",
        "customer_intent": "test",
        "mentioned_product_or_area": None,
        "time_reference": None,
        "requested_action": "test",
        "sensitive_flags": flags or ["none"],
    }


class TestDeterministicRisk:
    def test_low_risk_for_benign_ticket(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("payment_issue", "medium", 0.9),
            _make_entities(),
        )
        assert r["risk_level"] == "low"
        assert r["auto_reply_allowed"] is True
        assert r["must_escalate"] is False

    def test_security_category_always_escalates(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("account_security", "high", 0.9),
            _make_entities(["security_risk"]),
        )
        assert r["must_escalate"] is True
        assert r["risk_level"] == "high"

    def test_personal_data_flag_escalates(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("account_management", "low", 0.9),
            _make_entities(["personal_data_request"]),
        )
        assert r["must_escalate"] is True

    def test_financial_advice_blocks_auto_reply(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("product_question", "low", 0.9),
            _make_entities(["financial_advice_request"]),
        )
        assert r["auto_reply_allowed"] is False
        assert r["must_escalate"] is False  # not a hard escalation

    def test_critical_urgency_escalates(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("payment_issue", "critical", 0.9),
            _make_entities(),
        )
        assert r["must_escalate"] is True
        assert r["risk_level"] == "high"

    def test_low_confidence_marks_ambiguous(self):
        r = _deterministic_review(
            _make_ticket(),
            _make_classification("other", "low", 0.50),  # below 0.60 threshold
            _make_entities(),
        )
        # _ambiguous is a private key injected before LLM call
        assert r.get("_ambiguous") is True
        assert r["risk_level"] == "medium"


# ── reply validator ───────────────────────────────────────────────────────────

def _make_draft(
    ticket_id="T1",
    reply_text="Thank you for contacting us. We will look into this shortly.",
    tone="professional",
    contains_disallowed=False,
    handoff_note=None,
):
    return {
        "ticket_id": ticket_id,
        "reply_text": reply_text,
        "tone": tone,
        "contains_disallowed_content": contains_disallowed,
        "handoff_note": handoff_note,
    }


def _make_risk(must_escalate=False, auto_reply_allowed=True):
    return {
        "ticket_id": "T1",
        "risk_level": "low",
        "auto_reply_allowed": auto_reply_allowed,
        "must_escalate": must_escalate,
        "blocking_reasons": [],
    }


class TestReplyValidator:
    def test_valid_reply_passes(self):
        v = validate_reply(_make_draft(), _make_risk())
        assert v["valid"] is True
        assert v["issues"] == []

    def test_missing_ticket_id_fails(self):
        draft = _make_draft()
        draft["ticket_id"] = None
        v = validate_reply(draft, _make_risk())
        assert v["valid"] is False
        assert any("ticket_id" in i for i in v["issues"])

    def test_empty_reply_text_fails(self):
        v = validate_reply(_make_draft(reply_text=""), _make_risk())
        assert v["valid"] is False
        assert any("empty" in i for i in v["issues"])

    def test_exceeds_length_limit_fails(self):
        long_reply = "x" * 1300
        v = validate_reply(_make_draft(reply_text=long_reply), _make_risk())
        assert v["valid"] is False
        assert any("exceeds" in i for i in v["issues"])

    def test_financial_advice_phrase_fails(self):
        v = validate_reply(
            _make_draft(reply_text="You should buy this stock immediately."),
            _make_risk(),
        )
        assert v["valid"] is False
        assert any("financial advice" in i for i in v["issues"])

    def test_unverified_resolution_fails(self):
        v = validate_reply(
            _make_draft(reply_text="Your issue has been resolved."),
            _make_risk(),
        )
        assert v["valid"] is False

    def test_model_self_flag_fails(self):
        v = validate_reply(_make_draft(contains_disallowed=True), _make_risk())
        assert v["valid"] is False
        assert any("self-reported" in i for i in v["issues"])

    def test_must_escalate_without_handoff_fails(self):
        v = validate_reply(
            _make_draft(handoff_note=None),
            _make_risk(must_escalate=True),
        )
        assert v["valid"] is False
        assert any("handoff_note" in i for i in v["issues"])

    def test_must_escalate_with_handoff_passes(self):
        v = validate_reply(
            _make_draft(
                reply_text="Our specialist team will reach out to you shortly.",
                handoff_note="Escalate to security team.",
            ),
            _make_risk(must_escalate=True),
        )
        assert v["valid"] is True

    def test_validate_all_returns_one_per_ticket(self):
        drafts = [_make_draft("T1"), _make_draft("T2")]
        risks = [_make_risk(), _make_risk()]
        risks[1]["ticket_id"] = "T2"
        results = validate_all(drafts, risks)
        assert len(results) == 2
        assert {r["ticket_id"] for r in results} == {"T1", "T2"}
