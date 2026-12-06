#!/usr/bin/env python3
"""Summarize a tester run using the common tasks from the team's ULT table."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read_tasks(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {row["task_id"]: row for row in rows}
    if len(rows) != 200 or len(by_id) != 200:
        raise ValueError(f"expected 200 distinct task records in {path}")
    return by_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference_summary.read_text())
    earlier = read_tasks(args.run / "tasks.jsonl")
    fifth = read_tasks(args.run / "tasks-k5.jsonl")
    if earlier.keys() != fifth.keys():
        raise ValueError("query 1/2 and query 5 task IDs differ")
    scores = {task: {entry["k"]: entry["metrics"] for entry in
                     earlier[task]["rounds"] + fifth[task]["rounds"]}
              for task in earlier}
    if any(set(prefixes) != {1, 2, 5} for prefixes in scores.values()):
        raise ValueError("incomplete query prefixes")
    expected = set(scores) - set(reference["excluded_task_ids"])
    if len(expected) != reference["common_scored_functions"]:
        raise ValueError("reference common-scored count differs")
    new_failures = sorted(task for task in expected if any(scores[task][k] is None for k in (1, 2, 5)))
    common = sorted(expected - set(new_failures))
    output = {"source_run": str(args.run), "tasks": len(scores),
              "reference_common_scored_functions": len(expected),
              "new_failures_vs_reference": new_failures,
              "common_scored_functions": len(common),
              "excluded_task_ids": sorted(set(scores) - set(common)),
              "source_sha256": {name: hashlib.sha256((args.run / name).read_bytes()).hexdigest()
                                for name in ("generations.json", "generations-k5.json",
                                             "tasks.jsonl", "tasks-k5.jsonl")},
              "rounds": {}}
    for k in (1, 2, 5):
        metrics = [scores[task][k] for task in common]
        if any(m["mutants"] <= 0 for m in metrics):
            raise ValueError("reference common task has no mutant")
        output["rounds"][str(k)] = {
            "mutation_score": mean(m["killed_mutants"] / m["mutants"] for m in metrics),
            "functions_with_valid_assertions": sum(m["valid_tests"] > 0 for m in metrics),
            "valid_assertions": sum(m["valid_tests"] for m in metrics),
            "submitted_assertions": sum(m["submitted_tests"] for m in metrics),
            "functions_with_mutants": len(metrics),
        }
    dest = args.run / "summary-matched.json"
    dest.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
