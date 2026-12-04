#!/usr/bin/env python3
"""Matched four-way choice: can candidate runtime values guide input mutation selection?"""
import argparse
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from execution_feedback import collect_batch
from lfm_grpo_gt import A1, MODEL
from runtime_input_only import render_call


LETTERS = "ABCD"


def format_choices(trace, tokenizer, limit=240):
    if trace.get("error"):
        return "", 0
    returns = trace.get("last_returns", {})
    exceptions = {entry.get("probe"): entry for entry in trace.get("snapshots", [])
                  if entry.get("kind") == "exception"}
    changes = [entry for entry in trace.get("changes", []) if entry.get("changes", 0)]
    observations = []
    for index in range(4):
        if index in exceptions:
            observation = {"choice": LETTERS[index],
                           "exception": exceptions[index].get("error")}
        elif str(index) in returns:
            observation = {"choice": LETTERS[index],
                           "return": returns[str(index)].get("return")}
        else:
            observation = {"choice": LETTERS[index], "observation": "unavailable"}
        observations.append(observation)
    change = next((entry for entry in changes if entry.get("probe") in range(4)), None)
    selected = {"candidate_behavior": observations}
    if change:
        selected["value_change"] = {key: change[key] for key in
                                    ("probe", "condition", "variable", "first", "last")
                                    if key in change}
    prefix = "\nCandidate execution observations (may be wrong; correct answers withheld):\n"
    while True:
        clue = prefix + json.dumps(selected, separators=(",", ":"), ensure_ascii=True)
        tokens = len(tokenizer.encode(clue, add_special_tokens=False))
        if tokens <= limit:
            return clue, tokens
        if "value_change" in selected:
            selected.pop("value_change")
        elif any("return" in item for item in observations):
            item = max((item for item in observations if "return" in item),
                       key=lambda part: len(repr(part["return"])))
            item["return"] = repr(item["return"])[:40]
            if len(repr(item["return"])) <= 42:
                item.pop("return")
                item["observation"] = "returned"
        else:
            return "", 0


def parse_choice(text):
    match = re.search(r"\b([ABCD])\b", text[:48].upper())
    return LETTERS.index(match.group(1)) if match else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--constrained-choice", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads((args.bank_dir / "protocol.json").read_text())
    ceiling = json.loads((args.bank_dir / "mutation_ceiling.json").read_text())
    bank = json.loads((args.bank_dir / "coder_bank.json").read_text())
    rows = pq.read_table(args.train_file).slice(protocol["offset"], protocol["tasks"]).to_pylist()
    assert [row["extra_info"]["question_id"] for row in rows] == bank["question_ids"]
    codes, _ = A1.extract_code_from_response(bank["coder_texts"])
    records = [record for record in ceiling["records"] if not record["error"] and
               len(record["mutations"]) == 4]
    candidate_codes = [codes[record["task"] * protocol["coder_n"] + record["candidate_index"]]
                       for record in records]
    probes = [[render_call(rows[record["task"]]["extra_info"]["function_name"], item)
               for item in record["mutations"]] for record in records]
    traces = collect_batch(candidate_codes, probes,
                           [rows[record["task"]]["extra_info"]["function_name"]
                            for record in records])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    clues = [format_choices(trace, tok) for trace in traces]
    args.output.mkdir(parents=True)
    prompts = {"control": [], "runtime": []}
    for record, choices, (clue, _) in zip(records, probes, clues):
        row = rows[record["task"]]
        shared = ("Question:\n" + row["clean_description"] + "\n\nFunction signature:\n" +
                  row["extra_info"]["function_declaration"] +
                  "\n\nOriginal valid input:\n" +
                  render_call(row["extra_info"]["function_name"], record["seed"]) +
                  "\n\nChoose one NEW input most likely to expose a bug in a candidate implementation:\n" +
                  "\n".join(f"{letter}: {call}" for letter, call in zip(LETTERS, choices)))
        instruction = "Reply with only one uppercase letter: A, B, C, or D."
        for arm in prompts:
            extra = clue if arm == "runtime" else ""
            prompts[arm].append([{"role": "system", "content": "You select adversarial test inputs."},
                                 {"role": "user", "content": shared + extra + "\n\n" + instruction}])
    encode = lambda messages: tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    max_prompt = max(len(tok.encode(encode(messages), add_special_tokens=False))
                     for arm in prompts for messages in prompts[arm])
    output_cap = 4 if args.constrained_choice else 16
    if max_prompt + output_cap > 4096:
        raise ValueError(f"prompt too long: {max_prompt}")
    print(json.dumps({"records": len(records), "max_prompt_tokens": max_prompt,
                      "nonempty_clues": sum(bool(clue) for clue, _ in clues),
                      "mean_clue_tokens": sum(tokens for _, tokens in clues) / max(1, len(clues)),
                      "collection_errors": sum(bool(trace.get("error")) for trace in traces)}), flush=True)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    engine = LLM(model=str(MODEL), tokenizer=str(MODEL), dtype="bfloat16",
                 seed=2026, max_model_len=4096, gpu_memory_utilization=0.75,
                 trust_remote_code=True)
    selected = {"protocol": {"coder_pool": str(args.bank_dir), "seed": 2026,
                             "max_output_tokens": output_cap, "generation_temperature": 0.0,
                             "constrained_choice": args.constrained_choice,
                             "candidate_execution_probes_per_record": 4,
                             "feedback_collected_for_both_arms": True},
                "records": []}
    predictions = {}
    structured = StructuredOutputsParams(choice=list(LETTERS)) if args.constrained_choice else None
    for arm in ("control", "runtime"):
        outputs = engine.generate([encode(messages) for messages in prompts[arm]],
            SamplingParams(n=1, temperature=0.0, max_tokens=output_cap, seed=2026,
                           structured_outputs=structured))
        predictions[arm] = [(parse_choice(req.outputs[0].text or ""), req.outputs[0].text or "")
                            for req in outputs]
    for index, record in enumerate(records):
        entry = {"task": record["task"], "question_id": record["question_id"],
                 "split": record["split"], "candidate_index": record["candidate_index"],
                 "clue_tokens": clues[index][1], "scores": record["scores"]}
        for arm in predictions:
            choice, text = predictions[arm][index]
            entry[arm] = {"choice": choice, "text": text[:100]}
        selected["records"].append(entry)
    selected["summary"] = {}
    for split in ("development", "evaluation"):
        subset = [record for record in selected["records"] if record["split"] == split]
        metrics = {"tasks": len(subset),
                   "oracle_discriminable_tasks": sum(any(gt and diff for gt, _, diff in r["scores"])
                                                      for r in subset)}
        for arm in predictions:
            picked = [(r, r[arm]["choice"]) for r in subset]
            metrics[arm] = {
                "valid_choices": sum(choice is not None for _, choice in picked),
                "gt_runnable_choices": sum(choice is not None and r["scores"][choice][0]
                                           for r, choice in picked),
                "discriminating_choices": sum(choice is not None and r["scores"][choice][0]
                                              and r["scores"][choice][2] for r, choice in picked),
                "discriminated_tasks": [r["task"] for r, choice in picked
                                        if choice is not None and r["scores"][choice][0]
                                        and r["scores"][choice][2]]}
        selected["summary"][split] = metrics
    (args.output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected["summary"]), flush=True)


if __name__ == "__main__":
    main()
