#!/usr/bin/env python3
"""Score GT-runnable, candidate-discriminating inputs without asking the LLM for an oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pyarrow.parquet as pq
from sandbox_fusion import RunCodeRequest, run_code

from lfm_grpo_gt import A1
from runtime_input_only import calls_from_text, input_key
from runtime_input_validity import repair_missing_arguments, validate


def score_inputs(job):
    reference, candidate, function_name, inputs = job
    script = ("import copy,json\nGT=" + repr(reference) + "\nCAND=" + repr(candidate) +
              "\nFN=" + repr(function_name) + "\nCASES=" + repr(inputs) + "\n"
              "def load(source):\n"
              "    namespace={}\n"
              "    try:\n"
              "        exec(compile(source,'candidate.py','exec'),namespace)\n"
              "        function=namespace.get(FN)\n"
              "        return function if callable(function) else None\n"
              "    except BaseException:\n"
              "        return None\n"
              "available=load(CAND) is not None\n"
              "results=[]\n"
              "for item in CASES:\n"
              "    try:\n"
              "        reference_fn=load(GT)\n"
              "        if reference_fn is None: raise RuntimeError('reference unavailable')\n"
              "        expected=reference_fn(*copy.deepcopy(item['args']),**copy.deepcopy(item['kwargs']))\n"
              "        gt_ok=True\n"
              "    except BaseException:\n"
              "        gt_ok=False\n"
              "    cand_ok=False\n"
              "    mismatch=False\n"
              "    if gt_ok and available:\n"
              "        try:\n"
              "            candidate_fn=load(CAND)\n"
              "            observed=candidate_fn(*copy.deepcopy(item['args']),**copy.deepcopy(item['kwargs']))\n"
              "            cand_ok=True\n"
              "            same=expected==observed\n"
              "            mismatch=not bool(same)\n"
              "        except BaseException:\n"
              "            mismatch=True\n"
              "    results.append([gt_ok,cand_ok,mismatch])\n"
              "print('__INPUT_SCORE__'+json.dumps({'candidate_available':available,'cases':results}))\n")
    try:
        reply = run_code(RunCodeRequest(code=script, language="python", run_timeout=20),
                         max_attempts=1, client_timeout=30)
        stdout = reply.run_result.stdout if reply.run_result else ""
        line = next(line for line in stdout.splitlines() if line.startswith("__INPUT_SCORE__"))
        data = json.loads(line[len("__INPUT_SCORE__"):])
        if len(data["cases"]) != len(inputs):
            raise ValueError("case count mismatch")
        return data, None
    except Exception as error:
        return None, type(error).__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--response-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repair-missing", action="store_true")
    args = ap.parse_args()
    summary = json.loads((args.bank_dir / "summary.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(0, summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    candidates = [codes[i * summary["coder_n"] + summary["candidate_selected"][i]]
                  for i in range(summary["tasks"])]
    seen = json.loads((args.response_dir / "seen_inputs.json").read_text())
    assert len(seen) == summary["tasks"] * summary["tester_n"]
    jobs, meta = [], []
    for arm in ("control", "runtime"):
        texts = json.loads((args.response_dir / f"inputs_{arm}.json").read_text())
        assert len(texts) == len(seen)
        for draft_index, text in enumerate(texts):
            task = draft_index // summary["tester_n"]
            function = rows[task]["extra_info"]["function_name"]
            parsed = calls_from_text(text, function, limit=2)
            repaired_count = 0
            if args.repair_missing:
                updated = []
                for proposed in parsed:
                    if validate(rows[task], proposed)[1] == "wrong_arguments":
                        repaired = repair_missing_arguments(rows[task], proposed, seen[draft_index])
                        if repaired is not None:
                            proposed = repaired
                            repaired_count += 1
                    updated.append(proposed)
                parsed = list({input_key(item): item for item in updated}.values())
            old = {input_key(item) for item in seen[draft_index]}
            novel = [item for item in parsed if input_key(item) not in old]
            accepted, rejected = [], []
            for item in novel:
                ok, reason = validate(rows[task], item)
                (accepted if ok else rejected).append(item if ok else reason)
            jobs.append((rows[task]["GT_code"], candidates[task], function, accepted))
            meta.append((arm, task, draft_index, len(parsed), repaired_count,
                         len(novel), rejected, accepted))
    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(score_inputs, jobs))
    metrics = {arm: {"parsed_literal_inputs": 0, "novel_literal_inputs": 0,
                     "arity_repairs": 0,
                     "contract_valid_inputs": 0, "contract_rejections": {},
                     "gt_runnable_inputs": 0, "discriminating_inputs": 0,
                     "unique_discriminating_inputs": 0, "discriminated_tasks": [],
                     "candidate_unavailable_tasks": [], "sandbox_failures": [],
                     "discriminating_cases": []} for arm in ("control", "runtime")}
    unique = {arm: set() for arm in metrics}
    for (arm, task, draft_index, parsed_count, repaired_count, novel_count, rejected, accepted), (result, error) in zip(meta, outcomes):
        item = metrics[arm]
        item["parsed_literal_inputs"] += parsed_count
        item["arity_repairs"] += repaired_count
        item["novel_literal_inputs"] += novel_count
        item["contract_valid_inputs"] += len(accepted)
        for reason in rejected:
            item["contract_rejections"][reason] = item["contract_rejections"].get(reason, 0) + 1
        if error:
            item["sandbox_failures"].append([draft_index, error])
            continue
        if not result["candidate_available"]:
            if task not in item["candidate_unavailable_tasks"]:
                item["candidate_unavailable_tasks"].append(task)
            continue
        for call, (gt_ok, candidate_ok, mismatch) in zip(accepted, result["cases"]):
            if gt_ok:
                item["gt_runnable_inputs"] += 1
            if gt_ok and mismatch:
                item["discriminating_inputs"] += 1
                unique[arm].add((task, input_key(call)))
                if task not in item["discriminated_tasks"]:
                    item["discriminated_tasks"].append(task)
                item["discriminating_cases"].append({"task": task, "draft": draft_index,
                                                     "input": call, "candidate_returned": candidate_ok})
    for arm in metrics:
        metrics[arm]["unique_discriminating_inputs"] = len(unique[arm])
        metrics[arm]["discriminated_tasks"].sort()
        metrics[arm]["candidate_unavailable_tasks"].sort()
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({arm: {k: v for k, v in m.items() if k != "discriminating_cases"}
                      for arm, m in metrics.items()}), flush=True)


if __name__ == "__main__":
    main()
