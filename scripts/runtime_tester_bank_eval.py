#!/usr/bin/env python3
"""Fixed coder bank: compare tester contexts before another training run."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import A1, MODEL, TRAIN
from lfm_dual_grpo_llm import tester_messages
from runtime_tester_context import prepare_tester_contexts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", type=Path, required=True)
    ap.add_argument("--tester", type=Path, default=MODEL)
    ap.add_argument("--train-file", type=Path, default=TRAIN)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tasks", type=int, default=16)
    ap.add_argument("--coder-n", type=int, default=2)
    ap.add_argument("--tester-n", type=int, default=2)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    rows = pq.read_table(args.train_file).slice(0, args.tasks).to_pylist()
    assert len(rows) == args.tasks
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    encode = lambda messages: tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    qids = [r["extra_info"]["question_id"] for r in rows]
    coder_engine = LLM(model=str(args.coder), tokenizer=str(MODEL), dtype="bfloat16",
                       seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                       trust_remote_code=True)
    coder_out = coder_engine.generate([encode(r["prompt"]) for r in rows],
        SamplingParams(n=args.coder_n, temperature=0.7, top_p=0.95, max_tokens=1024, seed=2026))
    coder_texts = [o.text for req in coder_out for o in req.outputs]
    (args.output / "coder_bank.json").write_text(json.dumps(
        {"question_ids": qids, "coder_texts": coder_texts}, indent=1) + "\n")
    del coder_engine
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()

    modes = ("code", "runtime_adaptive", "runtime_mismatch")
    context_by_mode, context_stats, selected_by_mode = {}, {}, {}
    for mode in modes:
        contexts, stats, selected = prepare_tester_contexts(
            rows, coder_texts, args.coder_n, mode, A1.extract_code_from_response,
            tok, probes_per_problem=2, max_feedback_tokens=128)
        context_by_mode[mode], context_stats[mode], selected_by_mode[mode] = contexts, stats, selected
        if mode != "code" and stats["feedback_collection_errors"] == len(rows):
            raise RuntimeError(f"all feedback collections failed for {mode}")
        print(json.dumps({"mode": mode, "context_stats": stats}), flush=True)
    assert selected_by_mode[modes[0]] == selected_by_mode[modes[1]] == selected_by_mode[modes[2]]
    codes, _ = A1.extract_code_from_response(coder_texts)
    selected_codes = [codes[i * args.coder_n + selected_by_mode["code"][i]]
                      for i in range(args.tasks)]

    tester_engine = LLM(model=str(args.tester), tokenizer=str(MODEL), dtype="bfloat16",
                        seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                        trust_remote_code=True)
    summary = {"tasks": args.tasks, "coder_n": args.coder_n, "tester_n": args.tester_n,
               "question_ids": qids, "coder": str(args.coder), "tester": str(args.tester),
               "train_file": str(args.train_file),
               "seed": 2026, "candidate_selected": selected_by_mode["code"], "modes": {}}
    for mode in modes:
        prompts = [encode(tester_messages(r, ctx)) for r, ctx in zip(rows, context_by_mode[mode])]
        max_prompt = max(len(tok.encode(p, add_special_tokens=False)) for p in prompts)
        if max_prompt + 1024 > 4096:
            raise ValueError(f"prompt exceeds context in {mode}: {max_prompt}")
        outputs = tester_engine.generate(prompts,
            SamplingParams(n=args.tester_n, temperature=0.7, top_p=0.95,
                           max_tokens=1024, seed=2026))
        texts = [o.text or " " for req in outputs for o in req.outputs]
        (args.output / f"tester_{mode}.json").write_text(json.dumps(texts, indent=1) + "\n")
        test_json, _ = A1.extract_testcase_from_response(texts)
        repeated = [test_json[i * args.tester_n + j]
                    for i in range(args.tasks) for j in range(args.tester_n)]
        result = A1.evaluate(selected_codes, repeated, [r["GT_code"] for r in rows], [])
        valid_code, valid_tests, invalid, total = result[:4]
        passed, gen_total = result[7], result[8]
        unique_by_task = [len(set(test for j in range(args.tester_n)
                                  for test in valid_tests[i * args.tester_n + j]))
                          for i in range(args.tasks)]
        denom = max(1, sum(gen_total))
        metrics = {"candidate_valid": sum(valid_code),
                   "submitted_tests": sum(total), "gt_consistent_tests": sum(total) - sum(invalid),
                   "executable_tests": sum(len(x) for x in valid_tests),
                   "invalid_tests": sum(invalid),
                   "gt_consistent_fraction": (sum(total) - sum(invalid)) / max(1, sum(total)),
                   "unique_executable_tests_per_task": sum(unique_by_task) / args.tasks,
                   "failure_fraction_on_seen_candidate_all_executable": (sum(gen_total) - sum(passed)) / denom,
                   "attacked_tasks": sum(any(gen_total[i * args.tester_n + j] > passed[i * args.tester_n + j]
                                             for j in range(args.tester_n)) for i in range(args.tasks)),
                   "generated_test_executions": sum(gen_total),
                   "context_stats": context_stats[mode]}
        summary["modes"][mode] = metrics
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"mode": mode, **metrics}), flush=True)


if __name__ == "__main__":
    main()
