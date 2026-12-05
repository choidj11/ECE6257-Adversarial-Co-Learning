"""Combine AST coverage with compact candidate runtime observations."""

import json

from feedback_signals import format_pilot_feedback

COMBINED_ARM = "branch-predicates-runtime"


def runtime_observations(trace):
    """Select linked execution clues using Jack's E5 priorities."""
    snapshots = trace.get("snapshots", [])
    changes = [entry for entry in trace.get("changes", []) if entry.get("changes")]
    failures = [entry for entry in snapshots if entry.get("kind") == "exception"]
    fields = {}
    if failures:
        failed = max(failures, key=lambda entry: (
            any(change["probe"] == entry["probe"] for change in changes), "index" in entry
        ))
        fields["exception"] = {key: failed[key] for key in
                               ("probe", "line", "error", "index", "length", "inputs")
                               if key in failed}
        changes = [entry for entry in changes if entry["probe"] == failed["probe"]]
        conditions = [entry for entry in snapshots
                      if entry.get("kind") == "condition" and entry["probe"] == failed["probe"]]
    else:
        conditions = [entry for entry in snapshots if entry.get("kind") == "condition"]

    if changes:
        change = min(changes, key=lambda entry: (
            abs(entry["line"] - failed["line"]) if failures else 0,
            entry.get("argument", False), -entry["changes"]
        ))
        fields["value_change"] = {key: change[key] for key in
                                  ("probe", "line", "variable", "first", "last")}
    elif conditions:
        condition = min(conditions, key=lambda entry: (
            abs(entry["line"] - failed["line"]) if failures else 0
        ))
        fields["branch_state"] = {key: condition[key] for key in ("probe", "line", "locals")}
    elif not failures and trace.get("last_returns"):
        returned = next(iter(trace["last_returns"].values()))
        fields["candidate_return"] = {key: returned[key] for key in ("probe", "line", "inputs", "return")}
    return fields


def format_combined_feedback(trace, tokenizer, max_tokens):
    """Keep the total cap shared and reserve at least two thirds for coverage."""
    fields = runtime_observations(trace) if not trace.get("error") else {}
    budget = min(128, max_tokens // 3)
    runtime = ""
    runtime_tokens = 0
    while fields:
        text = "\nCandidate execution observations:\n" + json.dumps(
            fields, separators=(",", ":"), ensure_ascii=True
        )
        tokens = len(tokenizer.encode(text, add_special_tokens=False))
        if tokens <= budget:
            runtime = text
            runtime_tokens = tokens
            break
        fields.pop(next(reversed(fields)))

    # The final encode also checks tokenizer interactions at the join.
    remaining = max_tokens - runtime_tokens
    while remaining > 0:
        coverage, _ = format_pilot_feedback(trace, "branch-predicates", tokenizer, remaining)
        if len(tokenizer.encode(coverage + runtime, add_special_tokens=False)) <= max_tokens:
            arcs, _ = format_pilot_feedback(trace, "coverage-arcs", tokenizer, remaining)
            return coverage + runtime, coverage != arcs, bool(runtime)
        remaining -= 1
    return "", False, False
