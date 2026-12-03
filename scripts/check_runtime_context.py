#!/usr/bin/env python3
"""Small real Sandbox Fusion check before a runtime-context training job."""
import json
from pathlib import Path

from transformers import AutoTokenizer
from execution_feedback import collect_feedback, format_feedback
from runtime_tester_context import select_informative_probes, restrict_trace


ROOT = Path(__file__).resolve().parents[1]
code = ("def pick(items):\n"
        "    i = 0\n"
        "    while i < len(items):\n"
        "        i += 1\n"
        "    return items[i]\n")
trace = collect_feedback(code, ["pick([1, 2])"])
failures = [s for s in trace.get("snapshots", []) if s.get("kind") == "exception"]
changes = [s for s in trace.get("changes", []) if s.get("variable") == "i"]
assert trace.get("branch_total") == trace.get("branch_covered") == 2, trace
assert trace.get("probe_outcomes") == ["IndexError"], trace
assert failures and failures[0]["inputs"] == {"items": [1, 2]}, trace
assert (failures[0]["index"], failures[0]["length"]) == (2, 2), trace
assert changes and (changes[0]["first"], changes[0]["last"]) == (0, 2), trace
tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True,
                                          local_files_only=True)
feedback, tokens = format_feedback(trace, "E2", tokenizer)
assert tokens <= 384 and "IndexError" in feedback and '"variable":"i"' in feedback, feedback
adaptive = collect_feedback(code, ["pick([])", "pick([1])", "pick([1, 2])", "pick([1, 2, 3])"])
assert adaptive.get("probe_arcs"), adaptive
chosen = select_informative_probes(adaptive, 2, 4)
clue, clue_tokens = format_feedback(restrict_trace(adaptive, chosen), "E5", tokenizer, 128)
assert clue_tokens <= 128 and "IndexError" in clue and '"variable":"i"' in clue, clue
print(json.dumps({"passed": True, "branch_covered": trace["branch_covered"],
                  "branch_total": trace["branch_total"], "feedback_tokens": tokens,
                  "execution_seconds": trace["execution_seconds"], "feedback": feedback,
                  "adaptive_selected": chosen, "adaptive_tokens": clue_tokens,
                  "adaptive_feedback": clue}, indent=2))
