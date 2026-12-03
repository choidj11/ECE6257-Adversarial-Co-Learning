#!/usr/bin/env python3
"""Matched second pass: revise identical first drafts with or without execution values."""
import argparse
import ast
import json
from pathlib import Path

import pyarrow.parquet as pq

from execution_feedback import collect_batch
from lfm_grpo_gt import A1, MODEL
from runtime_bank_valid_attack import clean_assertions
from self_test_runtime import format_self_test_feedback


REVISION = ("Revise your draft into up to eight distinct, standalone Python assert statements. "
            "Derive each expected answer from the Question. Candidate behavior may be wrong. "
            "Preserve tests you believe are correct and improve weak or redundant ones. "
            "Output only asserts inside one python code block. No functions, imports, or commentary.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--strategy", choices=("revise", "extend"), default="revise")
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
    probe_sets = [clean_assertions(text)[:4] for text in drafts]
    traces = collect_batch([selected[i] for i in task_indices], probe_sets,
                           [rows[i]["extra_info"]["function_name"] for i in task_indices])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    feedback = [format_self_test_feedback(trace, tok, 128) for trace in traces]
    summary = {"tasks": len(rows), "drafts": len(drafts), "draft_source": "tester_runtime_adaptive.json",
               "strategy": args.strategy,
               "question_ids": bank["question_ids"],
               "collection_errors": sum(bool(t.get("error")) for t in traces),
               "nonempty_clues": sum(bool(clue) for clue, _ in feedback),
               "mean_clue_tokens": sum(tokens for _, tokens in feedback) / len(feedback),
               "selected_candidate_indices": bank_summary["candidate_selected"],
               "seed": 2026}
    (args.output / "feedback_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)

    prompts = {"revision": [], "execution": []}
    for draft_index, draft in enumerate(drafts):
        task = task_indices[draft_index]
        row = rows[task]
        if args.strategy == "extend":
            calls = []
            for statement in clean_assertions(draft)[:8]:
                tree = ast.parse(statement)
                test = tree.body[0].test
                if isinstance(test, ast.Compare) and isinstance(test.left, ast.Call):
                    calls.append(ast.unparse(test.left))
            shared = ("Question:\n" + row["clean_description"] + "\n\nFunction signature:\n" +
                      row["extra_info"]["function_declaration"] +
                      "\n\nInputs already tested (do not repeat):\n" + "\n".join(calls))
            instruction = ("Add one or two NEW standalone assert statements with different, valid inputs. "
                           "Use the Question to derive correct expected answers; the candidate may be wrong. "
                           "The assistant response already begins with '```python\\nassert '. "
                           "Complete that first assertion, then optionally write one more assert. "
                           "No code definitions, explanations, or repeated inputs.")
        else:
            shared = ("Question:\n" + row["clean_description"] + "\n\nFunction signature:\n" +
                      row["extra_info"]["function_declaration"] + "\n\nYour first draft:\n" + draft)
            instruction = REVISION
        for arm in prompts:
            clue = feedback[draft_index][0] if arm == "execution" else ""
            prompts[arm].append([{"role": "system", "content": "You are a helpful test case generation assistant."},
                                 {"role": "user", "content": shared + clue + "\n\n" + instruction}])
    encode = lambda messages: tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = "```python\nassert " if args.strategy == "extend" else ""
    max_prompt = max(len(tok.encode(encode(msg), add_special_tokens=False))
                     for arm in prompts for msg in prompts[arm])
    max_output_tokens = 256 if args.strategy == "extend" else 1024
    if max_prompt + max_output_tokens > 4096:
        raise ValueError(f"prompt plus completion exceeds 4096 tokens: {max_prompt}")
    print(json.dumps({"max_prompt_tokens": max_prompt}), flush=True)
    from vllm import LLM, SamplingParams
    engine = LLM(model=str(MODEL), tokenizer=str(MODEL), dtype="bfloat16",
                 seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                 trust_remote_code=True)
    for arm in ("revision", "execution"):
        outputs = engine.generate([encode(msg) + prefix for msg in prompts[arm]],
                    SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                   max_tokens=max_output_tokens, seed=2026))
        texts = [(prefix + (req.outputs[0].text or " ") + "\n```") if prefix
                 else (req.outputs[0].text or " ") for req in outputs]
        (args.output / f"tester_{arm}.json").write_text(json.dumps(texts, indent=1) + "\n")
        print(json.dumps({"arm": arm, "outputs": len(texts),
                          "length_stops": sum(req.outputs[0].finish_reason == "length"
                                              for req in outputs)}), flush=True)


if __name__ == "__main__":
    main()
