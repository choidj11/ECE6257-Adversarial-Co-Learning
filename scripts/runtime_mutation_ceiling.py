#!/usr/bin/env python3
"""Measure whether safe seed mutations expose faults in a new fixed coder bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import A1
from runtime_input_only_score import score_inputs
from runtime_mutation import literal_seeds, mutate_seed


def select_tasks(audit, dev_limit):
    records = {(r["task"], r["candidate_index"]): r for r in audit["records"]}
    development = [(task, audit["hard_candidate_indices"][task])
                   for task in range(48) if task in audit["hard_failure_tasks"] and
                   audit["hard_candidate_indices"][task] is not None][:dev_limit]
    evaluation = []
    for task in range(48, audit["tasks"]):
        candidate = next((index for index in range(audit["coder_samples_per_task"])
                          if records[(task, index)]["parseable"]), None)
        if candidate is not None:
            evaluation.append((task, candidate))
    return development, evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--dev-limit", type=int, default=16)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    protocol = json.loads((args.bank_dir / "protocol.json").read_text())
    audit = json.loads((args.bank_dir / "candidate_audit.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(protocol["offset"], protocol["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    development, evaluation = select_tasks(audit, args.dev_limit)
    jobs, tags = [], []
    for split, items in (("development", development), ("evaluation", evaluation)):
        for task, candidate_index in items:
            row = rows[task]
            function = row["extra_info"]["function_name"]
            seeds = literal_seeds(row["GT_test"], function)
            if not seeds:
                tags.append((split, task, candidate_index, None, []))
                continue
            seed = seeds[0]
            mutations = mutate_seed(seed, 4)
            code = codes[task * protocol["coder_n"] + candidate_index]
            jobs.append((row["GT_code"], code, function, mutations))
            tags.append((split, task, candidate_index, seed, mutations))
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(score_inputs, jobs))
    outcome_iter = iter(outcomes)
    records = []
    for split, task, candidate_index, seed, mutations in tags:
        if seed is None:
            data, error = None, "no_literal_seed"
        else:
            data, error = next(outcome_iter)
        records.append({"split": split, "task": task,
                        "question_id": bank["question_ids"][task],
                        "candidate_index": candidate_index,
                        "seed": seed, "mutations": mutations,
                        "scores": data["cases"] if data else [], "error": error})
    result = {"protocol": {"source_offset": protocol["offset"],
                           "development_relative_rows": [0, 47],
                           "evaluation_relative_rows": [48, 79],
                           "development_candidate_selection": "reference-test-failing hard sample",
                           "evaluation_candidate_selection": "first parseable sample, without test outcome",
                           "seed_source": "literal inputs only from provided GT tests; expected values withheld",
                           "mutations_per_seed": 4},
              "summary": {}, "records": records}
    for split in ("development", "evaluation"):
        subset = [r for r in records if r["split"] == split]
        scored = [r for r in subset if not r["error"]]
        result["summary"][split] = {
            "selected_tasks": len(subset), "tasks_with_literal_seed": len(scored),
            "gt_runnable_mutations": sum(gt for r in scored for gt, _, _ in r["scores"]),
            "discriminating_mutations": sum(gt and mismatch for r in scored
                                            for gt, _, mismatch in r["scores"]),
            "discriminated_tasks": [r["task"] for r in scored
                                    if any(gt and mismatch for gt, _, mismatch in r["scores"])],
            "failures": [[r["task"], r["error"]] for r in subset if r["error"]]
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
