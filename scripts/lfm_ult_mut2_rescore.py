#!/usr/bin/env python3
"""Score the first two saved ULT Lite queries without generating new tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from lfm_ult_mutk import ROOT, score_task, summarize


def score_saved(run_dir, output_dir, workers):
    output_dir.mkdir(parents=True, exist_ok=False)
    original = json.loads((run_dir / "summary.json").read_text())
    dataset = ROOT / "data/UnLeakedTestBench/ULT_Lite.jsonl"
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != original["dataset_sha256"]:
        raise ValueError("ULT Lite dataset hash changed")
    rows = json.loads(dataset.read_text())
    generations = [json.loads(line) for line in (run_dir / "generations.jsonl").read_text().splitlines()]
    if len(rows) != 200 or len(generations) != 1000:
        raise ValueError("expected exactly 200 functions and five queries each")
    history = {str(row["task_id"]): {} for row in rows}
    for generation in generations:
        by_round = history[generation["task_id"]]
        if generation["round"] in by_round:
            raise ValueError("duplicate query round")
        by_round[generation["round"]] = generation["test"]
    if any(set(rounds) != set(range(1, 6)) for rounds in history.values()):
        raise ValueError("incomplete query rounds")
    measurement = (ROOT / "scripts/ult_measure.py").read_text()
    profile = (ROOT / "scripts/profile_probe.py").read_text()

    def measure(row):
        tests = [history[str(row["task_id"])][k] for k in range(1, 6)]
        return score_task(row, tests, measurement, profile, ks=(2,))

    with ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(measure, rows))
    (output_dir / "task_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    stats = summarize(records, 2)
    stats["functions_with_valid_assertion"] = sum(
        r["score"]["2"] is not None and r["score"]["2"]["valid_tests"] > 0 for r in records)
    summary = {"source_run": str(run_dir), "dataset_sha256": original["dataset_sha256"],
               "tester": original["tester"], "round_seeds": original["round_seeds"][:2],
               "protocol": original["protocol"], "rounds": {"2": stats}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not stats["measured"]:
        raise RuntimeError("No tasks scored")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    score_saved(args.run_dir, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
