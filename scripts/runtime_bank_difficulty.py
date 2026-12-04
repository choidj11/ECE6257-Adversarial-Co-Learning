#!/usr/bin/env python3
"""Audit whether a fixed coder bank still has bugs exposed by provided tests."""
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
    bank_summary = json.loads((args.bank_dir / "summary.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(0, bank_summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    selected = [codes[i * bank_summary["coder_n"] + bank_summary["candidate_selected"][i]]
                for i in range(bank_summary["tasks"])]
    available = [parseable_code(code, row["extra_info"]["function_name"])
                 for code, row in zip(selected, rows)]
    jobs = [(row["GT_code"], code, list(row["GT_test"]))
            for code, row, ok in zip(selected, rows, available) if ok]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(score_pair, jobs))
    per_task = []
    for index, row in enumerate(rows):
        if not available[index]:
            per_task.append({"task": index, "question_id": bank["question_ids"][index],
                             "candidate_available": False})
            continue
        pairs, error = results.pop(0)
        gt_valid = sum(gt for gt, _ in pairs)
        attacks = sum(gt and not candidate for gt, candidate in pairs)
        per_task.append({"task": index, "question_id": bank["question_ids"][index],
                         "candidate_available": True,
                         "provided_test_modules": len(row["GT_test"]),
                         "gt_passing_test_modules": gt_valid,
                         "candidate_failures_on_gt_passing_modules": attacks,
                         "sandbox_error": error})
    output = {"tasks": len(rows), "available_candidates": sum(available),
              "candidate_failure_tasks": [x["task"] for x in per_task
                                          if x.get("candidate_failures_on_gt_passing_modules", 0)],
              "gt_passing_test_modules": sum(x.get("gt_passing_test_modules", 0) for x in per_task),
              "candidate_failures_on_gt_passing_modules": sum(
                  x.get("candidate_failures_on_gt_passing_modules", 0) for x in per_task),
              "sandbox_failures": [x["task"] for x in per_task if x.get("sandbox_error")],
              "per_task": per_task}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "per_task"}), flush=True)


if __name__ == "__main__":
    main()
