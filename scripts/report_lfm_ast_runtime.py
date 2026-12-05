"""Write the matched coder and ULT Lite tester comparison as Markdown."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ROOT / "artifacts/lfm3-kodcode-coverage-mb2"
RUN = ROOT / "artifacts/lfm3-kodcode-ast-runtime"
ARMS = {
    "base": "Untrained LFM3",
    "candidate-only": "Candidate only",
    "coverage-arcs": "Raw arcs",
    "branch-predicates": "AST predicates",
    "branch-predicates-runtime": "AST predicates + runtime values",
}


def read_tasks(path):
    records = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        task_id = record["task_id"]
        if task_id in records:
            raise ValueError(f"Duplicate task ID {task_id} in {path}")
        records[task_id] = record
    return records


def coder_table():
    baselines = ROOT / "report/lfm3-dual-coverage"
    sources = {"base": ROOT / "report/lfm3-full-val/base"}
    sources.update({arm: baselines / arm for arm in ARMS if arm not in
                    ("base", "branch-predicates-runtime")})
    sources["branch-predicates-runtime"] = RUN / "full-val/branch-predicates-runtime"
    task_ids = [set(read_tasks(source / "tasks.jsonl")) for source in sources.values()]
    if len(task_ids[0]) != 542 or any(ids != task_ids[0] for ids in task_ids):
        raise ValueError("Coder validation task IDs differ")
    rows = [
        "| Coder | Greedy pass@1 (1K) | Greedy pass@1 (4K) | Sampled pass@1 | Pass@8 | Truncations (1K / 4K) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, source in sources.items():
        scores = json.loads((source / "summary.json").read_text())["all"]
        metrics = " | ".join(f"{scores[key]:.2%}" for key in (
            "greedy_pass_at_1", "greedy4096_pass_at_1", "sampled_pass_at_1", "pass_at_8"
        ))
        trunc = f'{scores["greedy_truncated"]} / {scores["greedy4096_truncated"]}'
        rows.append(f"| {ARMS[arm]} | {metrics} | {trunc} |")
    return "\n".join(rows)


def tester_table():
    all_scores = {}
    for arm in ARMS:
        source = RUN / "tester-ult" if arm == "branch-predicates-runtime" else CONTROLS / "tester-ult" / arm
        records = read_tasks(source / "tasks.jsonl")
        fifth = read_tasks(source / "tasks-k5.jsonl")
        if len(records) != 200 or records.keys() != fifth.keys():
            raise ValueError(f"Incomplete tester records for {arm}")
        all_scores[arm] = {
            task: {entry["k"]: entry["metrics"] for entry in record["rounds"] + fifth[task]["rounds"]}
            for task, record in records.items()
        }
    task_ids = set(all_scores["base"])
    if any(set(scores) != task_ids for scores in all_scores.values()):
        raise ValueError("Tester validation task IDs differ")
    rounds = (1, 2, 5)
    common = sorted(task for task in task_ids if all(
        scores[task][k] is not None for scores in all_scores.values() for k in rounds
    ))
    if not common:
        raise ValueError("No common tester tasks scored successfully")
    rows = [
        "| Tester | Mut@1 | Mut@2 | Mut@5 | Functions with a valid assertion by query 5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, scores in all_scores.items():
        mutation = [mean(
            scores[task][k]["killed_mutants"] / scores[task][k]["mutants"]
            for task in common if scores[task][k]["mutants"]
        ) for k in rounds]
        metrics = " | ".join(f"{value:.2%}" for value in mutation)
        valid = sum(scores[task][5]["valid_tests"] > 0 for task in common)
        rows.append(f"| {ARMS[arm]} | {metrics} | {valid}/{len(common)} |")
    return f"All rows use the same {len(common)} of 200 successfully scored functions.\n\n" + "\n".join(rows)


def training_summary():
    metrics = RUN / "branch-predicates-runtime/metrics.jsonl"
    steps = {}
    for line in metrics.read_text().splitlines():
        record = json.loads(line)
        if record["event"] == "step":
            steps[record["step"]] = record
    if set(steps) != set(range(1, 2423)):
        raise ValueError("Combined training records are incomplete")
    labels = sum(row["coverage_label_visible"] for row in steps.values())
    runtime = sum(row["runtime_visible"] for row in steps.values())
    errors = sum(row["coverage_collection_errors"] for row in steps.values())
    return (
        f"Completed all {len(steps):,} optimizer steps. Across 9,688 training problems, "
        f"{labels:,} prompts displayed an AST label and {runtime:,} displayed runtime observations. "
        f"The collector recorded {errors:,} errors."
    )


def main():
    report = (
        "# LFM3 AST coverage and runtime feedback results\n\n"
        "See [the experiment protocol](LFM3_AST_RUNTIME.md) for training and evaluation details.\n\n"
        f"{training_summary()}\n\n"
        f"## Coder validation\n\n{coder_table()}\n\n"
        f"## Tester validation\n\n{tester_table()}\n"
    )
    (ROOT / "LFM3_AST_RUNTIME_RESULTS.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
