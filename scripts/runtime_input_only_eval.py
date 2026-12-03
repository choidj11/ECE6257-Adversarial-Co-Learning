#!/usr/bin/env python3
"""Matched diagnostic: does candidate-only runtime context yield better new inputs?"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from execution_feedback import collect_batch
from lfm_grpo_gt import A1, MODEL
from runtime_bank_valid_attack import clean_assertions
from runtime_input_only import inputs_from_assertions, render_call
from self_test_runtime import format_self_test_feedback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    bank_summary = json.loads((args.bank_dir / "summary.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    drafts = json.loads((args.bank_dir / "tester_runtime_adaptive.json").read_text())
    rows = pq.read_table(args.train_file).slice(0, bank_summary["tasks"]).to_pylist()
    assert [r["extra_info"]["question_id"] for r in rows] == bank["question_ids"]
    assert len(drafts) == len(rows) * bank_summary["tester_n"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    selected = [codes[i * bank_summary["coder_n"] + bank_summary["candidate_selected"][i]]
                for i in range(len(rows))]
    task_indices = [i // bank_summary["tester_n"] for i in range(len(drafts))]
    assertions = [clean_assertions(draft) for draft in drafts]
    seen = [inputs_from_assertions(statements, rows[task]["extra_info"]["function_name"])
            for task, statements in zip(task_indices, assertions)]
    (args.output / "seen_inputs.json").write_text(json.dumps(seen, indent=1) + "\n")
    traces = collect_batch([selected[i] for i in task_indices],
                           [statements[:4] for statements in assertions],
                           [rows[i]["extra_info"]["function_name"] for i in task_indices])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    feedback = [format_self_test_feedback(trace, tok, 128) for trace in traces]
    summary = {"tasks": len(rows), "drafts": len(drafts), "seed": 2026,
               "draft_source": "tester_runtime_adaptive.json", "inputs_per_draft": 2,
               "candidate_selection": bank_summary["candidate_selected"],
               "nonempty_clues": sum(bool(clue) for clue, _ in feedback),
               "collection_errors": sum(bool(trace.get("error")) for trace in traces),
               "mean_clue_tokens": sum(tokens for _, tokens in feedback) / len(feedback)}
    (args.output / "feedback_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    prompts = {"control": [], "runtime": []}
    prefixes = []
    for draft_index, task in enumerate(task_indices):
        row = rows[task]
        function = row["extra_info"]["function_name"]
        prefix = f"```python\n{function}("
        prefixes.append(prefix)
        previous = "\n".join(render_call(function, item) for item in seen[draft_index][:8])
        shared = ("Question:\n" + row["clean_description"] + "\n\nFunction signature:\n" +
                  row["extra_info"]["function_declaration"] +
                  "\n\nAlready tried inputs (do not repeat):\n" + (previous or "None"))
        instruction = ("Propose exactly two NEW, valid boundary-case inputs. Output only two " +
                       f"standalone calls to {function}, one per line, inside a python code block. " +
                       "Do not write asserts, expected answers, functions, or explanations. " +
                       f"The response already starts with '```python\\n{function}('; finish that call first.")
        for arm in prompts:
            clue = feedback[draft_index][0] if arm == "runtime" else ""
            prompts[arm].append([{"role": "system", "content": "You propose test inputs for Python functions."},
                                 {"role": "user", "content": shared + clue + "\n\n" + instruction}])
    encode = lambda messages: tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    max_tokens = 160
    max_prompt = max(len(tok.encode(encode(messages), add_special_tokens=False))
                     for arm in prompts for messages in prompts[arm])
    if max_prompt + max_tokens > 4096:
        raise ValueError(f"prompt plus completion exceeds 4096 tokens: {max_prompt}")
    print(json.dumps({"max_prompt_tokens": max_prompt, "max_output_tokens": max_tokens}), flush=True)
    from vllm import LLM, SamplingParams
    engine = LLM(model=str(MODEL), tokenizer=str(MODEL), dtype="bfloat16",
                 seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                 trust_remote_code=True)
    for arm in ("control", "runtime"):
        outputs = engine.generate([encode(msg) + prefix for msg, prefix in zip(prompts[arm], prefixes)],
                    SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                   max_tokens=max_tokens, seed=2026))
        texts = [prefix + (req.outputs[0].text or " ") + "\n```"
                 for req, prefix in zip(outputs, prefixes)]
        (args.output / f"inputs_{arm}.json").write_text(json.dumps(texts, indent=1) + "\n")
        print(json.dumps({"arm": arm, "outputs": len(texts),
                          "length_stops": sum(req.outputs[0].finish_reason == "length"
                                              for req in outputs)}), flush=True)


if __name__ == "__main__":
    main()
