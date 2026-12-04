#!/usr/bin/env python3
"""Score GT-valid tester assertions and actual candidate attacks on a saved bank."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq
from sandbox_fusion import RunCodeRequest, run_code

from lfm_grpo_gt import A1
from runtime_tester_context import parseable_code


def clean_assertions(text):
    extracted, _ = A1.extract_testcase_from_response([text or " "])
    assertions = json.loads(extracted[0]).get("assert_statements", [])
    if isinstance(assertions, str):
        assertions = assertions.splitlines()
    result = []
    for statement in assertions:
        if not isinstance(statement, str):
            continue
        try:
            tree = ast.parse(statement.strip())
        except (SyntaxError, ValueError):
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
            result.append(ast.unparse(tree.body[0]))
    return result


def score_pair(job):
    gt, candidate, assertions = job
    script = ("import json\nGT=" + repr(gt) + "\nCAND=" + repr(candidate) +
              "\nASSERTS=" + repr(assertions) + "\n"
              "out=[]\nfor stmt in ASSERTS:\n"
              "    pair=[]\n"
              "    for source in (GT,CAND):\n"
              "        namespace={}\n"
              "        try:\n"
              "            exec(compile(source,'candidate.py','exec'),namespace)\n"
              "            exec(compile(stmt,'test.py','exec'),namespace)\n"
              "            pair.append(True)\n"
              "        except BaseException:\n"
              "            pair.append(False)\n"
              "    out.append(pair)\n"
              "print('__SCORES__'+json.dumps(out))\n")
    try:
        reply = run_code(RunCodeRequest(code=script, language="python", run_timeout=20),
                         max_attempts=1, client_timeout=30)
        stdout = reply.run_result.stdout if reply.run_result else ""
        line = next(line for line in stdout.splitlines() if line.startswith("__SCORES__"))
        scores = json.loads(line[len("__SCORES__"):])
        if len(scores) != len(assertions):
            raise ValueError("score count mismatch")
        return scores, None
    except Exception as error:
        return [], type(error).__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--response-dir", type=Path)
    ap.add_argument("--modes", nargs="+", default=["code", "runtime_adaptive", "runtime_mismatch"])
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    response_dir = args.response_dir or args.bank_dir
    output_path = args.output or response_dir / "valid_attack.json"
    summary = json.loads((args.bank_dir / "summary.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(0, summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    selected = [codes[i * summary["coder_n"] + summary["candidate_selected"][i]]
                for i in range(summary["tasks"])]
    available = [parseable_code(code, row["extra_info"]["function_name"])
                 for code, row in zip(selected, rows)]
    excluded = [i for i, ok in enumerate(available) if not ok]
    jobs, tags, assertions_by_job = [], [], []
    for mode in args.modes:
        texts = json.loads((response_dir / f"tester_{mode}.json").read_text())
        assert len(texts) == summary["tasks"] * summary["tester_n"]
        for i, text in enumerate(texts):
            task = i // summary["tester_n"]
            if not available[task]:
                continue
            statements = clean_assertions(text)
            jobs.append((rows[task]["GT_code"], selected[task], statements))
            tags.append((mode, task))
            assertions_by_job.append(statements)
    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(score_pair, jobs))
    metrics = {}
    for mode in args.modes:
        records = [(task, statements, scores, error)
                   for (tag, task), statements, (scores, error)
                   in zip(tags, assertions_by_job, outcomes) if tag == mode]
        failed = [(task, error) for task, _, _, error in records if error]
        valid, attack = 0, 0
        hit_tasks = set()
        unique_valid = {i: set() for i in range(summary["tasks"])}
        for task, statements, scores, error in records:
            if error:
                continue
            for statement, (gt_pass, candidate_pass) in zip(statements, scores):
                if gt_pass:
                    valid += 1
                    unique_valid[task].add(statement)
                    if not candidate_pass:
                        attack += 1
                        hit_tasks.add(task)
        metrics[mode] = {"parsed_assertions": sum(len(s) for _, s, _, _ in records),
                         "eligible_tasks": sum(available),
                         "excluded_candidate_tasks": excluded,
                         "gt_valid_assertions": valid, "gt_valid_attacks": attack,
                         "attack_fraction_of_gt_valid": attack / max(1, valid),
                         "attacked_tasks": len(hit_tasks),
                         "unique_gt_valid_per_task": sum(map(len, unique_valid.values())) / max(1, sum(available)),
                         "sandbox_failures": failed}
        print(json.dumps({"mode": mode, **metrics[mode]}), flush=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
