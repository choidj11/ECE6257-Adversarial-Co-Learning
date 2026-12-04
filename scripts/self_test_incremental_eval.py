#!/usr/bin/env python3
"""Count distinct GT-valid attacks added beyond the shared first tester draft."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import A1
from runtime_bank_valid_attack import clean_assertions, score_pair
from runtime_tester_context import parseable_code


def distinct(statements):
    return list(dict.fromkeys(statements))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--response-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    summary = json.loads((args.bank_dir / "summary.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(0, summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    candidates = [codes[i * summary["coder_n"] + summary["candidate_selected"][i]]
                  for i in range(summary["tasks"])]
    available = [parseable_code(code, row["extra_info"]["function_name"])
                 for code, row in zip(candidates, rows)]
    excluded = [i for i, ok in enumerate(available) if not ok]
    drafts = json.loads((args.bank_dir / "tester_runtime_adaptive.json").read_text())
    responses = {arm: json.loads((args.response_dir / f"tester_{arm}.json").read_text())
                 for arm in ("revision", "execution")}
    assert all(len(x) == len(drafts) == summary["tasks"] * summary["tester_n"]
               for x in responses.values())
    jobs, meta = [], []
    for task in range(summary["tasks"]):
        if not available[task]:
            continue
        sl = slice(task * summary["tester_n"], (task + 1) * summary["tester_n"])
        base = distinct([stmt for text in drafts[sl] for stmt in clean_assertions(text)])
        for arm in ("revision", "execution"):
            additions = distinct([stmt for text in responses[arm][sl]
                                  for stmt in clean_assertions(text)])
            novel = [stmt for stmt in additions if stmt not in base]
            all_statements = base + novel
            jobs.append((rows[task]["GT_code"], candidates[task], all_statements))
            meta.append((task, arm, len(base), len(novel), all_statements))
    with ThreadPoolExecutor(max_workers=8) as pool:
        scored = list(pool.map(score_pair, jobs))
    result = {arm: {"unique_base_assertions": 0, "unique_new_assertions": 0,
                    "eligible_tasks": sum(available), "excluded_candidate_tasks": excluded,
                    "unique_base_gt_valid_attacks": 0, "unique_new_gt_valid_attacks": 0,
                    "base_attacked_tasks": [], "newly_attacked_tasks": [],
                    "combined_attacked_tasks": [], "sandbox_failures": []}
              for arm in responses}
    for (task, arm, base_count, novel_count, statements), (pairs, error) in zip(meta, scored):
        item = result[arm]
        if error:
            item["sandbox_failures"].append([task, error])
            continue
        item["unique_base_assertions"] += base_count
        item["unique_new_assertions"] += novel_count
        base_hits = [stmt for stmt, (gt, candidate) in zip(statements[:base_count], pairs[:base_count])
                     if gt and not candidate]
        new_hits = [stmt for stmt, (gt, candidate) in zip(statements[base_count:], pairs[base_count:])
                    if gt and not candidate]
        item["unique_base_gt_valid_attacks"] += len(base_hits)
        item["unique_new_gt_valid_attacks"] += len(new_hits)
        if base_hits:
            item["base_attacked_tasks"].append(task)
        if new_hits and not base_hits:
            item["newly_attacked_tasks"].append(task)
        if base_hits or new_hits:
            item["combined_attacked_tasks"].append(task)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
