#!/usr/bin/env python3
"""Check whether the fixed bank's incomplete coder outputs are length-limited."""
import argparse
import ast
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import A1, MODEL
from runtime_tester_context import parseable_code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--indices", type=int, nargs="+", default=[2, 10])
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows_all = pq.read_table(args.train_file).to_pylist()
    rows = [rows_all[i] for i in args.indices]
    from vllm import LLM, SamplingParams
    engine = LLM(model=str(args.coder), tokenizer=str(MODEL), dtype="bfloat16",
                 seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                 trust_remote_code=True)
    tok = engine.get_tokenizer()
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False,
                add_generation_prompt=True, enable_thinking=False) for r in rows]
    outputs = engine.generate(prompts, SamplingParams(
        n=2, temperature=0.7, top_p=0.95, max_tokens=args.max_tokens, seed=2026))
    records = []
    for row_index, row, output in zip(args.indices, rows, outputs):
        target = row["extra_info"]["function_name"]
        for sample_index, sample in enumerate(output.outputs):
            text = sample.text
            code = A1.extract_code_from_response([text])[0][0]
            parseable = parseable_code(code, target)
            records.append({"row_index": row_index, "question_id": row["extra_info"]["question_id"],
                            "sample_index": sample_index, "finish_reason": sample.finish_reason,
                            "output_tokens": len(sample.token_ids), "closed_fence": text.count("```") % 2 == 0,
                            "parseable_target_code": parseable,
                            "code_length": len(code), "output_tail": text[-200:]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"max_tokens": args.max_tokens, "records": records}, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
