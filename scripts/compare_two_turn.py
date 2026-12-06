#!/usr/bin/env python3
"""Compare two saved two-turn runs on the same benchmark tasks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics


def load_run(path):
    summary = json.loads((path / "summary.json").read_text())
    records = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()]
    groups = defaultdict(dict)
    for record in records:
        task = record["task_id"]
        index = record["code_index"]
        if index in groups[task]:
            raise ValueError(f"duplicate candidate {task} {index}")
        groups[task][index] = record
    if len(groups) != summary["tasks"] or any(set(g) != set(range(9)) for g in groups.values()):
        raise ValueError(f"incomplete candidates in {path}")
    return summary, groups


def task_metrics(group):
    sampled = [group[i] for i in range(1, 9)]
    return {
        "greedy": int(group[0]["final_pass"]),
        "sampled": sum(x["final_pass"] for x in sampled) / 8,
        "pass8": int(any(x["final_pass"] for x in sampled)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime_summary, runtime = load_run(args.runtime)
    code_summary, code = load_run(args.code)
    if set(runtime) != set(code) or runtime_summary["tasks"] != code_summary["tasks"]:
        raise ValueError("task sets differ")
    for key in ("samples", "tester_sets", "k", "turn2_tokens"):
        if runtime_summary[key] != code_summary[key]:
            raise ValueError(f"protocol differs: {key}")
    out = {"tasks": len(runtime), "records_per_run": sum(map(len, runtime.values())),
           "protocol": "same 542 tasks, 1 greedy + 8 sampled candidates, 8 tester sets, tests feedback, 4096 turn-2 tokens",
           "comparison": {}}
    for metric, source_key in (("greedy", "greedy_final"),
                               ("sampled", "sampled_final"),
                               ("pass8", "pass_at_8_final")):
        ids = sorted(runtime)
        differences = [task_metrics(runtime[i])[metric] - task_metrics(code[i])[metric] for i in ids]
        rng = random.Random(2026 + len(metric))
        bootstrap = sorted(sum(differences[rng.randrange(len(ids))] for _ in ids) / len(ids)
                           for _ in range(3000))
        left = next(iter(runtime_summary["conditions"].values()))["all"][source_key]
        right = next(iter(code_summary["conditions"].values()))["all"][source_key]
        if abs(statistics.mean(differences) - (left - right)) > 1e-10:
            raise ValueError(f"summary mismatch for {metric}")
        out["comparison"][metric] = {
            "runtime": left, "code_only": right,
            "runtime_minus_code_pp": 100 * statistics.mean(differences),
            "paired_task_bootstrap_95_pp": [100 * bootstrap[74], 100 * bootstrap[2924]],
            "task_wins": sum(v > 0 for v in differences),
            "task_losses": sum(v < 0 for v in differences),
            "task_ties": sum(v == 0 for v in differences),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
