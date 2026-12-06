#!/usr/bin/env python3
"""Adapted ULT Lite mut@1/mut@5: five iterative one-assertion queries.

This uses the project's fixed 200-function ULT Lite subset and four bounded AST
mutants per function. It is not the official Cosmic-Ray ULT score. All outputs,
per-task scores, and the protocol are retained so other models can use the
identical evaluator.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path

from study_evaluation import execute, extract_code, mutations

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/LFM3-1.7B"


def first_assert(text):
    """Accept at most one top-level assertion per model response."""
    source = extract_code(text)
    try:
        tree = ast.parse(source)
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body):
            return ""
        imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        statement = next((n for n in tree.body if isinstance(n, ast.Assert)), None)
        return "\n".join(imports + [ast.unparse(statement)]) if statement else ""
    except (SyntaxError, ValueError):
        return ""


def score_task(row, tests, measurement, profile, ks=(1, 5)):
    try:
        mutants = mutations(row["code"])
    except Exception as error:
        return {"task_id": str(row["task_id"]), "mutants": 0,
                "score": {str(k): None for k in ks} | {"error": type(error).__name__ + ": " + str(error)}}
    results = {}
    for k in ks:
        script = (f"SOURCE={row['code']!r}\nGENERATED={tests[:k]!r}\nMUTANTS={mutants!r}\n"
                  f"FUT={row['func_name']!r}\nPROFILE_SOURCE={profile!r}\n" + measurement)
        try:
            execution = execute(script)
            messages = [line[len("__A1_ULT__"):] for line in execution.get("stdout", "").splitlines()
                        if line.startswith("__A1_ULT__")]
            results[str(k)] = json.loads(messages[-1]) if messages else None
            if not messages:
                results[str(k) + "_error"] = execution
        except Exception as error:
            results[str(k)] = None
            results[str(k) + "_error"] = type(error).__name__ + ": " + str(error)
    return {"task_id": str(row["task_id"]), "mutants": len(mutants), "score": results}


def summarize(records, k):
    valid = [r["score"][str(k)] for r in records if r["score"][str(k)] is not None]
    failed = len(records) - len(valid)
    killed = sum(r["killed_mutants"] for r in valid)
    mutants = sum(r["mutants"] for r in valid)
    macro = sum((r["killed_mutants"] / r["mutants"] if r["mutants"] else 0)
                for r in valid) / len(records)
    return {"tasks": len(records), "measured": len(valid), "failures": failed,
            "killed_mutants": killed, "mutants_measured": mutants,
            "mut_pooled": killed / mutants if mutants else None,
            "mut_macro_all_tasks": macro,
            "valid_tests": sum(r["valid_tests"] for r in valid),
            "submitted_tests": sum(r["submitted_tests"] for r in valid)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tester", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = ROOT / "data/UnLeakedTestBench/ULT_Lite.jsonl"
    all_rows = json.loads(source.read_text())
    rows = all_rows[:args.limit] if args.limit else all_rows
    assert len({str(r["task_id"]) for r in rows}) == len(rows)

    from vllm import LLM, SamplingParams
    model = LLM(model=args.tester, tokenizer=str(MODEL), dtype="bfloat16", seed=2026,
                max_model_len=8192, gpu_memory_utilization=0.85, trust_remote_code=True)
    tokenizer = model.get_tokenizer()
    history = {str(r["task_id"]): [] for r in rows}
    generations = []
    for round_index in range(1, 6):
        messages = []
        for row in rows:
            previous = history[str(row["task_id"])]
            prompt = ("Write exactly one new Python assert statement to test the function below. "
                      "The function is already defined. Do not redefine it. Compare its result "
                      "with the expected value. Return only one assert in a Python code block.\n"
                      f"Description:\n{row['prompt']}\nFunction:\n{row['code']}")
            if previous:
                prompt += "\nPrevious tests; choose a different case:\n" + "\n".join(previous)
            messages.append(tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False))
        lengths = [len(tokenizer.encode(m, add_special_tokens=False)) for m in messages]
        if max(lengths) + 1024 > 8192:
            raise ValueError(f"prompt exceeds context at round {round_index}: {max(lengths)}")
        # A new query must draw fresh randomness. Reusing the same request seed
        # at every round made most five-query sequences exact repeats.
        output = model.generate(messages, SamplingParams(
            temperature=0.7, top_p=0.95, max_tokens=1024, seed=2026 + round_index))
        for row, result in zip(rows, output):
            key = str(row["task_id"])
            raw = result.outputs[0].text
            test = first_assert(raw)
            history[key].append(test)
            generations.append({"task_id": key, "round": round_index, "raw": raw,
                                "test": test, "output_tokens": len(result.outputs[0].token_ids),
                                "finish_reason": result.outputs[0].finish_reason})
        print(f"round {round_index}/5 complete for {len(rows)} tasks", flush=True)
    (args.output_dir / "generations.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in generations))
    del model
    gc.collect()

    measurement = (ROOT / "scripts/ult_measure.py").read_text()
    profile = (ROOT / "scripts/profile_probe.py").read_text()
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda r: score_task(r, history[str(r["task_id"])],
                                              measurement, profile), rows))
    (args.output_dir / "task_scores.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records))
    summary = {"protocol": "ULT Lite 200, iterative one-assertion queries, bounded AST mutants (max 4), not official Cosmic-Ray ULT",
               "tester": args.tester, "seed": 2026, "temperature": 0.7,
               "top_p": 0.95, "tokens_per_query": 1024,
               "round_seeds": [2026 + k for k in range(1, 6)],
               "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "rounds": {str(k): summarize(records, k) for k in (1, 5)}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not any(summary["rounds"][str(k)]["measured"] for k in (1, 5)):
        raise RuntimeError("No ULT task was scored; refuse to report zero as a valid mutation result")


if __name__ == "__main__":
    main()
