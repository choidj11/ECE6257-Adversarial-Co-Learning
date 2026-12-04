#!/usr/bin/env python3
"""Generate a fixed pool of coder candidates for new micro-benchmark tasks."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from lfm_grpo_gt import MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--offset", type=int, default=16)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--coder-n", type=int, default=2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = pq.read_table(args.train_file).slice(args.offset, args.tasks).to_pylist()
    if len(rows) != args.tasks:
        raise ValueError("requested task range exceeds train file")
    args.output.mkdir(parents=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    encode = lambda messages: tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompts = [encode(row["prompt"]) for row in rows]
    max_prompt = max(len(tok.encode(prompt, add_special_tokens=False)) for prompt in prompts)
    if max_prompt + 1024 > 4096:
        raise ValueError(f"prompt too long: {max_prompt}")
    engine = LLM(model=str(args.coder), tokenizer=str(MODEL), dtype="bfloat16",
                 seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                 trust_remote_code=True)
    outputs = engine.generate(prompts, SamplingParams(
        n=args.coder_n, temperature=0.7, top_p=0.95, max_tokens=1024, seed=2026))
    texts = [output.text or " " for request in outputs for output in request.outputs]
    bank = {"question_ids": [row["extra_info"]["question_id"] for row in rows],
            "coder_texts": texts}
    (args.output / "coder_bank.json").write_text(json.dumps(bank, indent=1) + "\n")
    protocol = {"train_file": str(args.train_file), "offset": args.offset,
                "tasks": args.tasks, "coder_n": args.coder_n,
                "coder": str(args.coder), "seed": 2026, "temperature": 0.7,
                "top_p": 0.95, "max_output_tokens": 1024,
                "max_prompt_tokens": max_prompt,
                "length_stops": sum(output.finish_reason == "length"
                                    for request in outputs for output in request.outputs)}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(protocol), flush=True)


if __name__ == "__main__":
    main()
