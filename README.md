# Replayable Support Ticket Triage Pipeline

An offline AI workflow that reads a batch of customer support tickets, classifies each ticket, extracts structured operational signals, drafts safe customer replies, and produces a team-level triage summary.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run in mock mode (no API key needed)
python pipeline.py --mock

# Run with a real Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
python pipeline.py
```

## Pipeline Stages

The pipeline enforces a strict stage progression:

```
INIT
→ INPUTS_LOADED
→ POLICY_NORMALISED
→ TICKETS_PARSED
→ TICKETS_CLASSIFIED       (1 LLM call per ticket)
→ ENTITIES_EXTRACTED       (1 LLM call per ticket)
→ RISK_REVIEWED            (deterministic + optional LLM for ambiguous cases)
→ REPLIES_DRAFTED          (1 LLM call per ticket)
→ REPLIES_VALIDATED        (deterministic only)
→ REPLIES_REVIEWED         (1 LLM call per ticket — optional, skip with --no-reviewer)
→ BATCH_SUMMARY_GENERATED  (1 LLM call)
→ RESULTS_FINALISED
```

Current stage is written to `pipeline_state.json` after each transition.

## CLI Options

| Flag | Description |
|------|-------------|
| `--tickets PATH` | Path to input ticket JSON array (default: `tickets.json`) |
| `--policy PATH` | Path to optional policy Markdown file (default: `policy.md`) |
| `--model ID` | Anthropic model ID (default: `claude-sonnet-4-6`) |
| `--mock` | Use keyword-based mock LLM responses (no API key required) |
| `--force` | Re-run all stages even if output artifacts already exist |
| `--no-reviewer` | Skip the optional reply reviewer stage |

## Artifacts

| File | Stage | Description |
|------|-------|-------------|
| `tickets.json` | INPUT | Raw ticket array |
| `policy.md` | INPUT (optional) | Support reply policy |
| `ticket_classification.json` | Stage 1 | Category, urgency, confidence per ticket |
| `ticket_entities.json` | Stage 2 | Structured entity signals per ticket |
| `risk_review.json` | Stage 3 | Risk level, escalation flags per ticket |
| `reply_drafts.json` | Stage 4 | Customer-facing reply drafts |
| `reply_validation.json` | Stage 5 | Deterministic validation results |
| `reply_review.json` | Stage 6 | LLM quality review of each reply |
| `triage_summary.md` | Stage 7 | Batch operational summary |
| `llm_calls.jsonl` | All stages | One JSON record per LLM call |
| `pipeline_state.json` | All stages | Current pipeline stage (checkpoint) |

## Replayability

- Re-running the pipeline **skips** stages whose output files already exist.
- Use `--force` to re-run all stages from scratch.
- The pipeline can be interrupted and resumed at any stage.
- `llm_calls.jsonl` is appended on resume and reset on `--force`.

## Guardrails

### Deterministic (no LLM)
- Empty or missing reply text → validation failure
- Reply exceeds 1,200 characters → validation failure
- Prohibited phrases (financial advice, unverified resolution claims) → validation failure
- `must_escalate=true` without a `handoff_note` → validation failure
- Model self-reports `contains_disallowed_content=true` → validation failure

### LLM-assisted
- Low-confidence classifications (< 0.60) are automatically escalated and optionally reviewed by a supplemental LLM risk call.
- A separate reviewer LLM pass checks helpfulness, policy consistency, and risk alignment.

## Confidence and Fallback

The `confidence` field on each classification record (0.0–1.0) drives automatic escalation:
- Tickets with `confidence < 0.60` are automatically set to `requires_human=true`.
- If the ticket also passes through the deterministic risk reviewer with `_ambiguous=true`, an additional LLM call assesses whether the risk level should be elevated.

This rule is documented here and visible in `ticket_classification.json` via the appended `[auto-escalated: low confidence]` note.

## Mock Mode

Mock mode uses keyword matching on the ticket message to produce plausible responses for each stage. It exercises the full pipeline end-to-end without an API key. Results are deterministic (same input → same output).

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests cover:
- `loader.py`: file reading, missing-field validation
- `loader.py`: policy normalisation
- `risk_reviewer.py`: all deterministic rule branches
- `validator.py`: all validation checks

## Input File Format

`tickets.json` must be a JSON array where each object has at minimum:

```json
{
  "ticket_id": "string (required)",
  "customer_message": "string (required)",
  "created_at": "ISO-8601 (optional)",
  "channel": "string (optional)",
  "language": "string (optional)"
}
```

## Assumptions and Tradeoffs

1. **One LLM call per ticket per stage** — avoids batching multiple tickets into one prompt, which can cause the model to conflate or miss signals across tickets. Slower but more reliable and traceable.

2. **Tool use for structured output** — all LLM calls use Anthropic's tool_use feature with a forced tool choice. This gives schema-validated JSON without brittle text parsing.

3. **Deterministic validation is non-negotiable** — the LLM validator is a quality reviewer, not a gatekeeper. The deterministic checks in `validator.py` are always applied and cannot be bypassed.

4. **Risk review errs on the side of escalation** — any ambiguity (low confidence, security flag, data deletion request) routes to a human. False positives are preferable to automated resolution of sensitive cases.

5. **Mock mode uses keyword heuristics** — good enough to exercise all code paths without an API key, but not a substitute for real LLM calls in production.

6. **No external dependencies beyond `anthropic`** — the pipeline is runnable from a clean checkout with a single `pip install`.
