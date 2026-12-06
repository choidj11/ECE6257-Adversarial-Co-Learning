#!/usr/bin/env python3
"""Paired ULT Lite mutation comparison with a fixed task-level bootstrap."""
import argparse
import json
from pathlib import Path
import random
import statistics


def read_run(path):
    summary = json.loads((path / "summary.json").read_text())
    records = [json.loads(s) for s in (path / "task_scores.jsonl").read_text().splitlines()]
    keyed = {r["task_id"]: r for r in records}
    if len(keyed) != len(records):
        raise ValueError(f"duplicate task ID in {path}")
    return summary, keyed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 5],
                    help="mutation query prefixes to compare (default: 1 5)")
    args = ap.parse_args()
    runtime, a = read_run(args.runtime)
    code, b = read_run(args.code)
    if runtime["dataset_sha256"] != code["dataset_sha256"]:
        raise ValueError("dataset hash mismatch")
    for key in ("seed", "temperature", "top_p", "tokens_per_query", "round_seeds", "protocol"):
        if runtime.get(key) != code.get(key):
            raise ValueError(f"generation protocol mismatch: {key}")
    if runtime.get("round_seeds") != code.get("round_seeds"):
        raise ValueError("round seed protocol mismatch")
    if set(a) != set(b) or len(a) != 200:
        raise ValueError("task IDs differ or not all 200 ULT Lite tasks were scored")
    ids = sorted(a)
    out = {"tasks": len(ids), "dataset_sha256": runtime["dataset_sha256"],
           "runtime_tester": runtime["tester"], "code_tester": code["tester"],
           "protocol": runtime["protocol"],
           "failure_rule": "A timed-out measurement contributes zero killed mutants over its known mutant count.",
           "rounds": {}}
    for k in args.rounds:
        differences = []
        matched_measured = []
        for task_id in ids:
            left = a[task_id]["score"][str(k)]
            right = b[task_id]["score"][str(k)]
            if a[task_id]["mutants"] != b[task_id]["mutants"]:
                raise ValueError(f"mutant denominator mismatch: {task_id}")
            denom = a[task_id]["mutants"]
            diff = ((left["killed_mutants"] if left else 0) -
                    (right["killed_mutants"] if right else 0)) / denom if denom else 0
            differences.append(diff)
            if left is not None and right is not None:
                matched_measured.append(diff)
        rng = random.Random(2026 + k)
        samples = sorted(sum(differences[rng.randrange(len(ids))] for _ in ids) / len(ids)
                         for _ in range(3000))
        out["rounds"][str(k)] = {
            "runtime_mut_macro": runtime["rounds"][str(k)]["mut_macro_all_tasks"],
            "code_mut_macro": code["rounds"][str(k)]["mut_macro_all_tasks"],
            "paired_difference_pp": 100 * statistics.mean(differences),
            "both_measured_tasks": len(matched_measured),
            "both_measured_difference_pp": 100 * statistics.mean(matched_measured),
            "runtime_failures": runtime["rounds"][str(k)]["failures"],
            "code_failures": code["rounds"][str(k)]["failures"],
            "wins": sum(x > 0 for x in differences),
            "losses": sum(x < 0 for x in differences),
            "ties": sum(x == 0 for x in differences),
            "paired_task_bootstrap_95_pp": [100 * samples[74], 100 * samples[2924]],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
