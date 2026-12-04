#!/usr/bin/env python3
"""Audit both saved coder samples per task to see if the small bank can be made harder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import A1
from runtime_bank_valid_attack import score_pair
from runtime_tester_context import parseable_code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    summary_path = args.bank_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else json.loads(
        (args.bank_dir / "protocol.json").read_text())
    offset = summary.get("offset", 0)
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(offset, summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    original_indices = summary.get("candidate_selected")
    if original_indices is None:
        original_indices = [None] * summary["tasks"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    jobs, keys = [], []
    records = []
    for task, row in enumerate(rows):
        for candidate in range(summary["coder_n"]):
            code = codes[task * summary["coder_n"] + candidate]
            valid = parseable_code(code, row["extra_info"]["function_name"])
            record = {"task": task, "candidate_index": candidate, "parseable": valid,
                      "provided_test_modules": len(row["GT_test"])}
            records.append(record)
            if valid:
                jobs.append((row["GT_code"], code, list(row["GT_test"])))
                keys.append((task, candidate))
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(score_pair, jobs))
    indexed = {(r["task"], r["candidate_index"]): r for r in records}
    for key, (pairs, error) in zip(keys, outcomes):
        record = indexed[key]
        record["gt_passing_test_modules"] = sum(gt for gt, _ in pairs)
        record["candidate_failures"] = sum(gt and not candidate for gt, candidate in pairs)
        record["sandbox_error"] = error
    hard = []
    for task in range(summary["tasks"]):
        options = [r for r in records if r["task"] == task and r["parseable"] and
                   not r.get("sandbox_error")]
        chosen = (max(options, key=lambda r: (r["candidate_failures"],
                                              r["candidate_index"] == original_indices[task]))
                  if options else None)
        hard.append(chosen["candidate_index"] if chosen else None)
    result = {"tasks": summary["tasks"], "coder_samples_per_task": summary["coder_n"],
              "offset": offset, "original_candidate_indices": original_indices,
              "hard_candidate_indices": hard,
              "original_failure_tasks": [i for i, original in enumerate(original_indices)
                                         if original is not None and
                                         indexed[(i, original)].get("candidate_failures", 0)],
              "hard_failure_tasks": [i for i, candidate in enumerate(hard)
                                     if candidate is not None and
                                     indexed[(i, candidate)].get("candidate_failures", 0)],
              "records": records}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    main()
