#!/usr/bin/env python3
"""
Replayable support ticket triage pipeline.

Usage:
    python pipeline.py                        # real LLM calls (requires ANTHROPIC_API_KEY)
    python pipeline.py --mock                 # mock mode (no API key needed)
    python pipeline.py --mock --force         # re-run all stages even if artifacts exist
    python pipeline.py --tickets my.json      # custom ticket file
    python pipeline.py --no-reviewer          # skip optional reviewer stage

Artifacts are written next to this file. Re-running without --force skips
stages whose output already exists (checkpoint resume).
"""

import argparse
import json
import sys
from pathlib import Path

from llm_client import LLMClient
from stages.loader import load_tickets, load_policy, normalise_policy
from stages.classifier import classify_all
from stages.extractor import extract_all
from stages.risk_reviewer import review_all
from stages.drafter import draft_all
from stages.validator import validate_all
from stages.reply_reviewer import review_all as reviewer_all
from stages.summarizer import generate_summary


# ── Stage name constants ──────────────────────────────────────────────────────

STAGE_INIT = "INIT"
STAGE_INPUTS_LOADED = "INPUTS_LOADED"
STAGE_POLICY_NORMALISED = "POLICY_NORMALISED"
STAGE_TICKETS_PARSED = "TICKETS_PARSED"
STAGE_TICKETS_CLASSIFIED = "TICKETS_CLASSIFIED"
STAGE_ENTITIES_EXTRACTED = "ENTITIES_EXTRACTED"
STAGE_RISK_REVIEWED = "RISK_REVIEWED"
STAGE_REPLIES_DRAFTED = "REPLIES_DRAFTED"
STAGE_REPLIES_VALIDATED = "REPLIES_VALIDATED"
STAGE_REPLIES_REVIEWED = "REPLIES_REVIEWED"
STAGE_BATCH_SUMMARY_GENERATED = "BATCH_SUMMARY_GENERATED"
STAGE_RESULTS_FINALISED = "RESULTS_FINALISED"

STATE_FILE = Path("pipeline_state.json")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_json(path: str | Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_or_run(path: str | Path, force: bool, fn, *args):
    """Return cached artifact if it exists and --force is not set; otherwise run fn."""
    p = Path(path)
    if p.exists() and not force:
        print(f"  [skip] {p.name} already exists.")
        return _read_json(p)
    result = fn(*args)
    _write_json(p, result)
    return result


def _set_stage(stage: str) -> None:
    STATE_FILE.write_text(json.dumps({"current_stage": stage}), encoding="utf-8")
    print(f"→ {stage}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    tickets_path: str = "tickets.json",
    policy_path: str = "policy.md",
    model: str = "claude-sonnet-4-6",
    mock: bool = False,
    force: bool = False,
    run_reviewer: bool = True,
) -> None:
    _set_stage(STAGE_INIT)

    # ── 1. Load inputs ────────────────────────────────────────────────────────
    _set_stage(STAGE_INPUTS_LOADED)
    tickets = load_tickets(tickets_path)
    raw_policy = load_policy(policy_path)
    print(f"  Loaded {len(tickets)} ticket(s).")
    print(f"  Policy: {'found' if raw_policy else 'not found (proceeding without)'}.")

    # ── 2. Normalise policy ───────────────────────────────────────────────────
    _set_stage(STAGE_POLICY_NORMALISED)
    policy_text = normalise_policy(raw_policy)

    # ── 3. Parse tickets ──────────────────────────────────────────────────────
    _set_stage(STAGE_TICKETS_PARSED)
    # Validation already done by load_tickets(); record ticket_ids for reference.
    ticket_ids = [t["ticket_id"] for t in tickets]
    print(f"  Ticket IDs: {ticket_ids}")

    # ── Initialise LLM client ─────────────────────────────────────────────────
    # llm_calls.jsonl is reset at the start of a fresh run (force) or appended otherwise.
    log_path = Path("llm_calls.jsonl")
    if force and log_path.exists():
        log_path.unlink()

    llm = LLMClient(model=model, mock=mock, log_file=str(log_path))

    # ── 4. Classify tickets ───────────────────────────────────────────────────
    _set_stage(STAGE_TICKETS_CLASSIFIED)
    classifications = _load_or_run(
        "ticket_classification.json",
        force,
        classify_all,
        llm, tickets, policy_text,
    )
    print(f"  Classified {len(classifications)} ticket(s).")

    # Confidence-based fallback: escalate low-confidence classifications
    for c in classifications:
        if float(c.get("confidence", 1.0)) < 0.60 and not c.get("requires_human"):
            c["requires_human"] = True
            c.setdefault("short_reason", "")
            c["short_reason"] += " [auto-escalated: low confidence]"
    # Re-save with any confidence adjustments
    _write_json("ticket_classification.json", classifications)

    # ── 5. Extract entities ───────────────────────────────────────────────────
    _set_stage(STAGE_ENTITIES_EXTRACTED)
    entities = _load_or_run(
        "ticket_entities.json",
        force,
        extract_all,
        llm, tickets, classifications,
    )
    print(f"  Extracted entities for {len(entities)} ticket(s).")

    # ── 6. Risk review ────────────────────────────────────────────────────────
    _set_stage(STAGE_RISK_REVIEWED)
    risks = _load_or_run(
        "risk_review.json",
        force,
        review_all,
        llm, tickets, classifications, entities,
    )
    print(f"  Risk reviewed {len(risks)} ticket(s).")

    # ── 7. Draft replies ──────────────────────────────────────────────────────
    _set_stage(STAGE_REPLIES_DRAFTED)
    drafts = _load_or_run(
        "reply_drafts.json",
        force,
        draft_all,
        llm, tickets, classifications, entities, risks, policy_text,
    )
    print(f"  Drafted {len(drafts)} reply/replies.")

    # ── 8. Validate replies ───────────────────────────────────────────────────
    _set_stage(STAGE_REPLIES_VALIDATED)
    validations = validate_all(drafts, risks)
    _write_json("reply_validation.json", validations)
    invalid = [v for v in validations if not v["valid"]]
    if invalid:
        print(f"  WARNING: {len(invalid)} reply/replies failed validation:")
        for v in invalid:
            for issue in v["issues"]:
                print(f"    {v['ticket_id']}: {issue}")
    else:
        print(f"  All {len(validations)} replies passed validation.")

    # ── 9. Reviewer pass (optional) ───────────────────────────────────────────
    if run_reviewer:
        _set_stage(STAGE_REPLIES_REVIEWED)
        reviews = _load_or_run(
            "reply_review.json",
            force,
            reviewer_all,
            llm, tickets, risks, drafts, validations,
        )
        print(f"  Reviewed {len(reviews)} reply/replies.")

    # ── 10. Batch summary ─────────────────────────────────────────────────────
    _set_stage(STAGE_BATCH_SUMMARY_GENERATED)
    summary_path = Path("triage_summary.md")
    if summary_path.exists() and not force:
        print(f"  [skip] triage_summary.md already exists.")
        summary_md = summary_path.read_text(encoding="utf-8")
    else:
        summary_md = generate_summary(
            llm, tickets, classifications, entities, risks, drafts, validations
        )
        summary_path.write_text(summary_md, encoding="utf-8")
    print("  Triage summary written.")

    # ── 11. Finalise ──────────────────────────────────────────────────────────
    _set_stage(STAGE_RESULTS_FINALISED)

    artifacts = [
        "ticket_classification.json",
        "ticket_entities.json",
        "risk_review.json",
        "reply_drafts.json",
        "reply_validation.json",
        "triage_summary.md",
        "llm_calls.jsonl",
    ]
    if run_reviewer:
        artifacts.insert(-2, "reply_review.json")

    print("\nArtifacts produced:")
    for a in artifacts:
        p = Path(a)
        size = p.stat().st_size if p.exists() else 0
        print(f"  {'✓' if p.exists() else '✗'} {a}  ({size} bytes)")

    print("\nPipeline complete.")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replayable support ticket triage pipeline."
    )
    parser.add_argument(
        "--tickets", default="tickets.json", help="Path to ticket JSON array file."
    )
    parser.add_argument(
        "--policy", default="policy.md", help="Path to optional policy Markdown file."
    )
    parser.add_argument(
        "--model", default="claude-sonnet-4-6", help="Anthropic model ID."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM responses (no API key required).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all stages even if artifacts already exist.",
    )
    parser.add_argument(
        "--no-reviewer",
        action="store_true",
        help="Skip the optional reviewer LLM pass.",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            tickets_path=args.tickets,
            policy_path=args.policy,
            model=args.model,
            mock=args.mock,
            force=args.force,
            run_reviewer=not args.no_reviewer,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except EnvironmentError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
