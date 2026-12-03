#!/usr/bin/env python3
"""Inspect adaptive feedback on 20 real training tasks without training a model.

This uses ground-truth implementations as a plumbing check, not as evidence of
bug detection or model improvement. No expected test answers enter the clue.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from execution_feedback import collect_feedback, format_feedback
from runtime_tester_context import (parseable_code, restrict_trace,
                                    select_informative_probes, select_probe_pool)


ROOT = Path(__file__).resolve().parents[1]
rows = pq.read_table(ROOT / "artifacts/study/train128_fast.parquet").slice(0, 20).to_pylist()
tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"),
                                          trust_remote_code=True, local_files_only=True)
records = []
for i, row in enumerate(rows):
    info = row["extra_info"]
    code = row["GT_code"]
    if not parseable_code(code, info["function_name"]):
        code = info["function_declaration"] + code
    if not parseable_code(code, info["function_name"]):
        records.append({"index": i, "question_id": info["question_id"],
                        "error": "ground_truth_code_not_parseable"})
        continue
    probes = select_probe_pool(row["GT_test"], 4)
    trace = collect_feedback(code, probes)
    chosen = select_informative_probes(trace, 2, len(probes))
    selected = restrict_trace(trace, chosen)
    clue, tokens = format_feedback(selected, "E5", tokenizer, 128)
    records.append({"index": i, "question_id": info["question_id"],
                    "probes_tried": len(probes), "selected": chosen,
                    "collection_error": trace.get("error"),
                    "selected_exception": any(x.get("kind") == "exception"
                                              for x in selected.get("snapshots", [])),
                    "value_change": bool(selected.get("changes")),
                    "feedback_tokens": tokens, "clue": clue})
out = ROOT / "artifacts/runtime-study-v3/smoke20.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(records, indent=2) + "\n")
print(json.dumps({"tasks": len(records),
                  "collection_errors": sum(bool(r.get("collection_error")) for r in records),
                  "unparseable_gt": sum(r.get("error") == "ground_truth_code_not_parseable" for r in records),
                  "selected_exceptions": sum(bool(r.get("selected_exception")) for r in records),
                  "selected_changes": sum(bool(r.get("value_change")) for r in records),
                  "nonempty_clues": sum(bool(r.get("clue")) for r in records),
                  "mean_tokens": sum(r.get("feedback_tokens", 0) for r in records)/len(records),
                  "output": str(out)}, indent=2))
