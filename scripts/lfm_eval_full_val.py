#!/usr/bin/env python3
"""Coder evaluation on the full Code-A1 validation set (HumanEval+ 164 + MBPP+ 378 = 542 tasks).

Same prompt, decoding and harness as lfm_eval_vllm.py (Jack's 64-task protocol), with two changes:
  * all 542 tasks instead of the seed-2026 first 64;
  * check(candidate) is called after the tests. The 64-task protocol (lfm_eval_vllm.py and the
    in-process eval) never calls it, so there a task "passes" whenever the code defines the function;
  * the 128 KB program-size limit is raised to 4 MB, because 22 tasks have test files larger
    than 128 KB and could not pass even with the GT solution.
Before scoring, every GT solution is run through the same harness to establish the ceiling.

Reports greedy pass@1 at 1024 tokens (comparable with earlier evals), greedy pass@1 at 4096
tokens, and sampled pass@1 / pass@8 (8 samples, T 0.7, top-p 0.95, 1024 tokens), overall and
per benchmark. The `in_held64` flag marks the 64 tasks used by the in-process eval.
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from lfm3_dual_baseline import extract_code, isolated_run
from lfm_grpo_gt import MODEL, ROOT
from lfm3_passk_eval import pass_at_k

MAX_BYTES = 4 * 1024 * 1024
TIMEOUT = 20


def all_rows():
    rows = pq.read_table(ROOT / "Code-A1/code/rl/val_data/validation_data_mix.parquet").to_pylist()
    rows = [r for r in rows if r.get("GT_code") and r.get("test") and r.get("prompt")
            and r.get("extra_info", {}).get("function_name") and r.get("extra_info", {}).get("function_declaration")]
    shuffled = list(rows)
    random.Random(2026).shuffle(shuffled)
    held = {r["extra_info"]["question_id"] for r in shuffled[:64]}
    return rows, held


def run(row, code):
    # The tests only define check(...); it must be called, as Code-A1's reward.py does.
    program = (code + "\n\ncandidate = " + row["extra_info"]["function_name"] + "\n" + row["test"]
               + "\n\ncheck(candidate)\n")
    return bool(isolated_run(program, timeout=TIMEOUT, max_bytes=MAX_BYTES)[0])


def summarize(recs, samples):
    n = len(recs)
    if not n:
        return {}
    return {"tasks": n,
            "gt_solvable": sum(r["gt_pass"] for r in recs),
            "greedy_pass_at_1": sum(r["greedy_pass"] for r in recs) / n,
            "greedy_truncated": sum(r["greedy_truncated"] for r in recs),
            "greedy4096_pass_at_1": sum(r["greedy4096_pass"] for r in recs) / n,
            "greedy4096_truncated": sum(r["greedy4096_truncated"] for r in recs),
            "sampled_pass_at_1": sum(pass_at_k(samples, r["sampled_correct"], 1) for r in recs) / n,
            "pass_at_8": sum(pass_at_k(samples, r["sampled_correct"], 8) for r in recs) / n,
            "correct_samples": sum(r["sampled_correct"] for r in recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(MODEL))
    ap.add_argument("--label", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--subset", choices=("all", "held64", "other478"), default="all")
    args = ap.parse_args()
    out = args.output_dir / args.label
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)

    rows, held = all_rows()
    if args.subset == "held64":
        rows = [r for r in rows if r["extra_info"]["question_id"] in held]
    elif args.subset == "other478":
        rows = [r for r in rows if r["extra_info"]["question_id"] not in held]
    pool = ThreadPoolExecutor(args.workers)
    def gt_code(r):
        # HumanEval+ GT_code holds only the function body; prepend the declaration (with imports).
        code = r["GT_code"]
        if not code.lstrip().startswith(("def", "import", "from", "class")):
            code = r["extra_info"]["function_declaration"] + code
        return code
    gt = list(pool.map(lambda r: run(r, gt_code(r)), rows))
    print(f"GT solvable: {sum(gt)}/{len(rows)}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.checkpoint, tokenizer=str(MODEL), dtype="bfloat16", seed=2026,
              max_model_len=8192, gpu_memory_utilization=0.85, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for r in rows]
    g = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
    g4 = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096))
    s = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024,
                                             n=args.samples, seed=2026))

    def score(i):
        row = rows[i]
        texts = [g[i].outputs[0].text, g4[i].outputs[0].text] + [o.text for o in s[i].outputs]
        passed = [run(row, extract_code(t)) for t in texts]
        return {"task_id": row["extra_info"]["question_id"], "source": row["data_source"],
                "in_held64": row["extra_info"]["question_id"] in held, "gt_pass": gt[i],
                "greedy_pass": passed[0], "greedy_truncated": g[i].outputs[0].finish_reason == "length",
                "greedy4096_pass": passed[1], "greedy4096_truncated": g4[i].outputs[0].finish_reason == "length",
                "sampled_correct": sum(passed[2:])}
    recs = list(pool.map(score, range(len(rows))))

    summary = {"checkpoint": args.checkpoint, "label": args.label, "subset": args.subset,
               "max_bytes": MAX_BYTES, "timeout_s": TIMEOUT,
               "all": summarize(recs, args.samples),
               "held64": summarize([r for r in recs if r["in_held64"]], args.samples)}
    for src in sorted({r["source"] for r in recs}):
        summary[src] = summarize([r for r in recs if r["source"] == src], args.samples)
    (out / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
