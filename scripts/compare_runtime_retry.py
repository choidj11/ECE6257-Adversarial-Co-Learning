#!/usr/bin/env python3
"""Compare blind retry with failing-test feedback for the same runtime candidates."""
import argparse
import json
from pathlib import Path
import random
import statistics

from compare_two_turn import task_metrics


def load_condition(path, suffix):
    summary = json.loads((path / "summary.json").read_text())
    matches = [name for name in summary["conditions"] if name.endswith(":" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one {suffix} condition in {path}, found {matches}")
    records = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()]
    records = [r for r in records if r["condition"] == matches[0]]
    groups = {}
    for record in records:
        by_index = groups.setdefault(record["task_id"], {})
        if record["code_index"] in by_index:
            raise ValueError("duplicate candidate")
        by_index[record["code_index"]] = record
    if len(groups) != summary["tasks"] or any(set(group) != set(range(9)) for group in groups.values()):
        raise ValueError("incomplete candidate records")
    return summary, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--blind", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    feedback_summary, feedback = load_condition(args.feedback, "tests")
    blind_summary, blind = load_condition(args.blind, "blind")
    if set(feedback) != set(blind):
        raise ValueError("task sets differ")
    for key in ("tasks", "samples", "tester_sets", "k", "turn2_tokens"):
        if feedback_summary[key] != blind_summary[key]:
            raise ValueError(f"protocol differs: {key}")
    for task_id in feedback:
        for index in range(9):
            left, right = feedback[task_id][index], blind[task_id][index]
            for key in ("turn1_pass", "valid", "valid_tester_tests"):
                if left[key] != right[key]:
                    raise ValueError(f"first-turn or tester flag mismatch: {task_id}/{index}/{key}")
            if left["flagged"] and not right["flagged"]:
                raise ValueError(f"blind retry missing a candidate shown feedback: {task_id}/{index}")
    # A feedback prompt can exceed its 2048-token context limit. Blind retry
    # uses the same tester flag but would otherwise retry these extra cases.
    # For the matched-budget comparison, revert those blind-only attempts to
    # their first-turn outcome.
    blind_raw_retries = sum(x["flagged"] for task in blind.values() for x in task.values())
    feedback_retries = sum(x["flagged"] for task in feedback.values() for x in task.values())
    matched_blind = {}
    for task_id in blind:
        matched_blind[task_id] = {}
        for index in range(9):
            original = blind[task_id][index]
            record = dict(original)
            if not feedback[task_id][index]["flagged"]:
                record["final_pass"] = record["turn1_pass"]
            matched_blind[task_id][index] = record
    ids = sorted(feedback)
    out = {"tasks": len(ids), "records_per_run": 9 * len(ids),
           "same_first_turn_and_tester_validity": True,
           "feedback_retries": feedback_retries, "blind_raw_retries": blind_raw_retries,
           "blind_extra_retries_reverted": blind_raw_retries - feedback_retries,
           "comparison": {}}
    for metric in ("greedy", "sampled", "pass8"):
        left = [task_metrics(feedback[i])[metric] for i in ids]
        right = [task_metrics(matched_blind[i])[metric] for i in ids]
        diff = [a - b for a, b in zip(left, right)]
        rng = random.Random(8090 + len(metric))
        bootstrap = sorted(sum(diff[rng.randrange(len(ids))] for _ in ids) / len(ids)
                           for _ in range(3000))
        out["comparison"][metric] = {
            "failing_test_feedback": statistics.mean(left),
            "blind_retry_matched_budget": statistics.mean(right),
            "blind_retry_raw": statistics.mean(task_metrics(blind[i])[metric] for i in ids),
            "feedback_minus_blind_pp": 100 * statistics.mean(diff),
            "paired_task_bootstrap_95_pp": [100 * bootstrap[74], 100 * bootstrap[2924]],
            "task_wins": sum(x > 0 for x in diff),
            "task_losses": sum(x < 0 for x in diff),
            "task_ties": sum(x == 0 for x in diff),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
