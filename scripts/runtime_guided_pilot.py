#!/usr/bin/env python3
"""Matched small-bank input-generation pilot; run where the v7 coder bank lives.

Each arm gets at most four candidate inputs. A single seed execution is shared
between arms; only the guided arm reads its candidate-only runtime trace.
Reference outputs are used solely after input generation for scoring.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq

from execution_feedback import collect_feedback
from lfm_grpo_gt import A1
from runtime_comparison_gap import comparison_gap_targets
from runtime_guided_mutation import guided_mutations
from runtime_input_only import input_key, render_call
from runtime_input_only_score import score_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads((args.bank_dir / "protocol.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    ceiling = json.loads((args.bank_dir / "mutation_ceiling.json").read_text())
    rows = pq.read_table(args.train_file).slice(protocol["offset"], protocol["tasks"]).to_pylist()
    if [row["extra_info"]["question_id"] for row in rows] != bank["question_ids"]:
        raise ValueError("bank and training rows differ")
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    source = [record for record in ceiling["records"]
              if not record["error"] and record["seed"] is not None
              and len(record["mutations"]) == 4]

    def prepare(record):
        row = rows[record["task"]]
        function = row["extra_info"]["function_name"]
        code = codes[record["task"] * protocol["coder_n"] + record["candidate_index"]]
        trace = collect_feedback(code, [render_call(function, record["seed"])], function)
        declaration = ast.parse(row["extra_info"]["function_declaration"] + "\n    pass").body[0]
        argument_names = [arg.arg for arg in declaration.args.args]
        gap_targets = comparison_gap_targets(trace, argument_names) if not trace.get("error") else {}
        def fill(items):
            native_count = len(items)
            seen = {input_key(item) for item in items}
            for item in record["mutations"]:
                if len(items) == 4:
                    break
                key = input_key(item)
                if key not in seen:
                    items.append(item)
                    seen.add(key)
            return items, native_count
        guided, guided_native = fill(guided_mutations(record["seed"], trace, 4)
                                     if not trace.get("error") else [])
        seed_only, seed_native = fill(guided_mutations(record["seed"], {}, 4))
        gap, gap_native = fill(guided_mutations(record["seed"], {}, 4,
                                                target_values=gap_targets))
        return row, code, function, trace, guided, guided_native, seed_only, seed_native, gap, gap_native, gap_targets

    with ThreadPoolExecutor(max_workers=4) as pool:
        prepared = list(pool.map(prepare, source))

    jobs, tags = [], []
    for record, (row, code, function, trace, guided, guided_native, seed_only, seed_native,
                 gap, gap_native, gap_targets) in zip(source, prepared):
        for arm, inputs, native_count in (("control", record["mutations"], None),
                                          ("seed_only", seed_only, seed_native),
                                          ("guided", guided, guided_native),
                                          ("gap_runtime", gap, gap_native)):
            jobs.append((row["GT_code"], code, function, inputs))
            tags.append((record, trace, arm, inputs, native_count, gap_targets))
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(score_inputs, jobs))

    result = {
        "protocol": {
            "bank_offset": protocol["offset"], "seed": protocol["seed"],
            "control": "v7 deterministic seed mutation",
            "guided": "candidate-only seed runtime values and observed input types",
            "seed_only": "same mutation policy as guided, with an empty runtime trace",
            "gap_runtime": "same mutation policy as seed_only, with candidate-executed comparison thresholds prioritized",
            "guided_fallback": "append distinct v7 mutations if fewer than four native guided inputs",
            "shared_seed_candidate_executions_per_task": 1,
            "max_candidate_inputs_per_arm": 4,
            "reference_outputs_visible_during_generation": False,
            "semantic_validity": "not automatically established; review raw differences before claiming hits",
        }, "records": [], "summary": {}
    }
    for (record, trace, arm, inputs, native_count, gap_targets), (data, error) in zip(tags, outcomes):
        result["records"].append({
            "task": record["task"], "question_id": record["question_id"],
            "split": record["split"], "candidate_index": record["candidate_index"],
            "arm": arm, "seed": record["seed"], "inputs": inputs,
            "native_count": native_count,
            "gap_targets": gap_targets if arm == "gap_runtime" else None,
            "candidate_seed_trace": trace if arm == "guided" else None,
            "scores": data["cases"] if data else [], "scoring_error": error,
            "trace_error": trace.get("error"),
        })
    for split in ("development", "evaluation"):
        for arm in ("control", "seed_only", "guided", "gap_runtime"):
            subset = [r for r in result["records"] if r["split"] == split and r["arm"] == arm]
            result["summary"][f"{split}/{arm}"] = {
                "tasks": len(subset), "generated_inputs": sum(len(r["inputs"]) for r in subset),
                "tasks_with_four_inputs": sum(len(r["inputs"]) == 4 for r in subset),
                "fallback_inputs": sum(len(r["inputs"]) - r["native_count"]
                                       for r in subset if r["native_count"] is not None),
                "tasks_with_gap_targets": sum(bool(r["gap_targets"]) for r in subset),
                "reference_runnable_inputs": sum(s[0] for r in subset for s in r["scores"]),
                "raw_differences": sum(s[0] and s[2] for r in subset for s in r["scores"]),
                "raw_difference_tasks": [r["task"] for r in subset
                                         if any(s[0] and s[2] for s in r["scores"])],
                "trace_errors": sum(bool(r["trace_error"]) for r in subset),
                "scoring_errors": sum(bool(r["scoring_error"]) for r in subset),
            }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
