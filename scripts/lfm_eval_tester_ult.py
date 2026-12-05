"""Evaluate LFM3 testers on the project's bounded ULT Lite protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from study_evaluation import execute, extract_code, mutations

SCRIPTS = Path(__file__).resolve().parent
PROMPT = (
    "Generate 8 assertion-based tests for the following Python function. "
    "The function is already defined; do not repeat or redefine it. "
    "Each test must be a standalone assert calling the function and comparing "
    "its result to an expected value. Return only assert statements inside "
    "one Python code block.\nDescription:\n{prompt}\nFunction:\n{code}"
)


def generate(rows, checkpoint, tokenizer_path, rounds, prior_generations):
    from vllm import LLM, SamplingParams

    llm = LLM(model=str(checkpoint), tokenizer=str(tokenizer_path), dtype="bfloat16",
              seed=2026, max_model_len=8192, gpu_memory_utilization=0.85,
              trust_remote_code=True)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=1024)
    prompts = [PROMPT.format(**row) for row in rows]
    if prior_generations:
        expected_ids = [str(row["task_id"]) for row in rows]
        if [record["task_id"] for record in prior_generations] != expected_ids:
            raise ValueError("Prior generations do not match the evaluation tasks")
        answers = [record["answers"] for record in prior_generations]
    else:
        answers = [[] for _ in rows]
    completed_rounds = len(answers[0])
    if any(len(responses) != completed_rounds for responses in answers):
        raise ValueError("Prior generations have inconsistent round counts")
    for round_index in range(completed_rounds, rounds):
        prompts_for_round = [
            prompt if round_index == 0 else
            prompt + "\nPreviously generated tests (generate distinct additional cases):\n"
            + "\n".join(response["text"] for response in prior)
            for prompt, prior in zip(prompts, answers, strict=True)
        ]
        encoded = [
            tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                          tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
            for prompt in prompts_for_round
        ]
        for prior, result in zip(answers, llm.generate(encoded, params), strict=True):
            output = result.outputs[0]
            prior.append({"text": output.text, "tokens": len(output.token_ids),
                          "finish_reason": output.finish_reason})
    return [{"task_id": str(row["task_id"]), "answers": responses}
            for row, responses in zip(rows, answers, strict=True)]


def evaluate(rows, generations, destination, score_rounds):
    profile = (SCRIPTS / "profile_probe.py").read_text()
    measurement = (SCRIPTS / "ult_measure.py").read_text()

    def score(pair):
        row, generation = pair
        assert str(row["task_id"]) == generation["task_id"]
        candidates = [extract_code(answer["text"]) for answer in generation["answers"]]
        mutants = mutations(row["code"])
        rounds = []
        for k in score_rounds:
            script = (f"SOURCE={row['code']!r}\nGENERATED={candidates[:k]!r}\nMUTANTS={mutants!r}\n"
                      f"FUT={row['func_name']!r}\nPROFILE_SOURCE={profile!r}\n" + measurement)
            execution = execute(script, timeout=30)
            marker = "__A1_ULT__"
            records = [line[len(marker):] for line in execution.get("stdout", "").splitlines()
                       if line.startswith(marker)]
            metrics = json.loads(records[-1]) if execution["passed"] and records else None
            rounds.append({"k": k, "metrics": metrics,
                           "execution_error": None if metrics is not None else execution})
        return {"task_id": generation["task_id"], "rounds": rounds}

    with destination.open("x") as output, ThreadPoolExecutor(max_workers=4) as pool:
        for index, record in enumerate(pool.map(score, zip(rows, generations, strict=True)), 1):
            print(json.dumps(record), file=output, flush=True)
            if index % 25 == 0:
                print(f"Scored {index}/{len(rows)} tasks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(2, 5), default=2)
    args = parser.parse_args()
    if not (args.checkpoint / "config.json").is_file():
        parser.error(f"Checkpoint unavailable: {args.checkpoint}")
    if args.checkpoint.parent.name.startswith("step-") and not (
        args.checkpoint.parent / "COMPLETE"
    ).is_file():
        parser.error(f"Checkpoint incomplete: {args.checkpoint}")
    rows = json.loads(args.dataset.read_text())
    if len(rows) != 200 or len({str(row["task_id"]) for row in rows}) != 200:
        parser.error("Expected the 200 distinct ULT Lite tasks")
    args.output.mkdir(parents=True, exist_ok=True)
    initial_file = args.output / "generations.json"
    generation_file = initial_file if args.rounds == 2 else args.output / "generations-k5.json"
    results_file = args.output / ("tasks.jsonl" if args.rounds == 2 else "tasks-k5.jsonl")
    if results_file.exists():
        parser.error(f"Results already exist: {results_file}")
    if generation_file.exists():
        generations = json.loads(generation_file.read_text())
    else:
        prior = json.loads(initial_file.read_text()) if initial_file.exists() else []
        generations = generate(rows, args.checkpoint, args.tokenizer, args.rounds, prior)
        generation_file.write_text(json.dumps(generations) + "\n")
    score_rounds = (1, 2) if args.rounds == 2 else (5,)
    evaluate(rows, generations, results_file, score_rounds)


if __name__ == "__main__":
    main()
