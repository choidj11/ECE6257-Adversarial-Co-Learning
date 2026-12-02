#!/usr/bin/env python3
"""Measure the context a coder needs when it is shown the tester's failing tests (feedback turn).

On a random sample of training problems, the original LFM3 (the starting point of dual training) plays
coder and black-box tester exactly as in lfm_dual_grpo_llm.py: 8 codes and 8 test sets per problem, tests
validated and expected values re-filled from GT_code by Code-A1 reward.evaluate. For every code that fails at
least one valid test, the failing tests are re-run on that code to record what it actually returned or raised
(Code-A1 only records `AssertionError()`), and a feedback turn is built:

    user:       original question prompt
    assistant:  previous answer (extracted code only, or the full completion)
    user:       failing tests (call, expected, got) + "fix the code"

Token counts are reported for several variants (all failing tests vs. the first K; code-only vs. full previous
completion; no previous turn). Then the coder answers the code-only/K=8 variant with up to 4096 new tokens, so
the completion budget of the second turn is measured too. Output: summary.json and records.jsonl.
"""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from lfm_dual_grpo_llm import actual_results, feedback_text, tester_messages
from lfm_grpo_gt import A1, MODEL, ROOT

def pct(xs):
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "p50": q(0.5), "p90": q(0.9), "p95": q(0.95),
            "p99": q(0.99), "max": xs[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, default=ROOT / "artifacts/study/train_full.parquet")
    ap.add_argument("--problems", type=int, default=256)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--value-chars", type=int, default=300)
    ap.add_argument("--turn2-max-tokens", type=int, default=4096)
    ap.add_argument("--coder", default=str(MODEL), help="coder checkpoint (default: original LFM3)")
    ap.add_argument("--tester", default=str(MODEL), help="tester checkpoint (default: original LFM3)")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    rows = pq.read_table(args.train_file).to_pylist()
    random.Random(7).shuffle(rows)
    rows = rows[:args.problems]
    n = args.n

    from vllm import LLM, SamplingParams
    same = args.coder == args.tester
    mk = lambda path, mem: LLM(model=path, tokenizer=str(MODEL), dtype="bfloat16", seed=0, max_model_len=8192,
                               gpu_memory_utilization=mem, trust_remote_code=True)
    llm = mk(args.coder, 0.85 if same else 0.42)
    tllm = llm if same else mk(args.tester, 0.42)
    tok = llm.get_tokenizer()
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    # token count exactly as the training script encodes prompts
    ntok = lambda msgs: len(tok(render(msgs), add_special_tokens=False)["input_ids"])
    # same sampling as training rollouts
    sp = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=1024, seed=0)
    c_out = llm.generate([render(r["prompt"]) for r in rows], sp)
    t_out = tllm.generate([render(tester_messages(r)) for r in rows], sp)
    c_txt = [o.text for ro in c_out for o in ro.outputs]
    c_trunc = [o.finish_reason == "length" for ro in c_out for o in ro.outputs]
    t_txt = [o.text for ro in t_out for o in ro.outputs]

    # Code-A1 grid evaluation: code i against the n test sets of its problem
    P = len(rows)
    codes, _ = A1.extract_code_from_response(c_txt)
    tests, _ = A1.extract_testcase_from_response(t_txt)
    grid = [tests[(i // n) * n + j] for i in range(P * n) for j in range(n)]
    gt = [rows[i // n]["GT_code"] for i in range(P * n)]
    (valid, valid_tests, _inv, _tot, _gp, _gt, _gf, gen_passed, gen_total, _gfm, _so, _to, _er, _at, _ap,
     gen_failed_tcs) = A1.evaluate(codes, grid, gt, [], [])

    # failing tests per code, deduplicated across its n test sets, ordered by how many sets contain them
    jobs = []
    for i in range(P * n):
        if not valid[i]:
            continue
        cnt = Counter(tc for j in range(n) for tc in gen_failed_tcs[i * n + j])
        failed = [tc for tc, _ in cnt.most_common()]
        if failed:
            jobs.append((i, failed))

    def run(job):
        i, failed = job
        calls, exps = zip(*[A1.extract_calls_answers(tc) for tc in failed])
        res = actual_results(codes[i], list(calls), args.value_chars, timeout=10)
        return i, [{"test": tc, "expected": e, "kind": res[k][0], "got": res[k][1]}
                   for k, (tc, e) in enumerate(zip(failed, exps))]
    with ThreadPoolExecutor(16) as ex:
        fb = dict(ex.map(run, jobs))

    records, turn2_prompts, turn2_idx = [], [], []
    for i, items in fb.items():
        row = rows[i // n]
        q = row["prompt"]
        code_msg = {"role": "assistant", "content": f"```python\n{codes[i]}\n```"}
        full_msg = {"role": "assistant", "content": c_txt[i]}
        v = lambda K, prev: (q + ([prev] if prev else []) +
                             [{"role": "user", "content": feedback_text(items[:K], args.value_chars)}])
        rec = {"code_index": i, "question_id": row["extra_info"]["question_id"], "failed_tests": len(items),
               "first_turn_truncated": c_trunc[i],
               "tokens": {"question": ntok(q),
                          "code_all": ntok(v(None, code_msg)), "code_k8": ntok(v(8, code_msg)),
                          "code_k4": ntok(v(4, code_msg)), "code_k2": ntok(v(2, code_msg)),
                          "full_all": ntok(v(None, full_msg)), "full_k8": ntok(v(8, full_msg)),
                          "noprev_k8": ntok(v(8, None))},
               "feedback_k8": feedback_text(items[:8], args.value_chars)}
        records.append(rec)
        turn2_prompts.append(render(v(8, code_msg)))
        turn2_idx.append(len(records) - 1)

    out2 = llm.generate(turn2_prompts, SamplingParams(n=1, temperature=1.0, top_p=1.0,
                                                      max_tokens=args.turn2_max_tokens, seed=0))
    for k, o in zip(turn2_idx, out2):
        records[k]["turn2_tokens"] = len(o.outputs[0].token_ids)
        records[k]["turn2_text"] = o.outputs[0].text
        fixed, _ = A1.extract_code_from_response([o.outputs[0].text])
        records[k]["turn2_code"] = fixed[0]
        records[k]["turn2_truncated"] = o.outputs[0].finish_reason == "length"
        records[k]["turn2_total"] = records[k]["tokens"]["code_k8"] + records[k]["turn2_tokens"]
    # first-turn completion lengths for reference
    first_len = [len(o.token_ids) for ro in c_out for o in ro.outputs]

    summary = {
        "coder": args.coder, "tester": args.tester, "problems": P, "codes": P * n, "valid_codes": sum(valid),
        "codes_failing_some_tester_test": len(records),
        "valid_tests_per_set": round(sum(len(x) for x in valid_tests) / len(valid_tests), 2),
        "failed_tests_per_failing_code": pct([r["failed_tests"] for r in records]),
        "first_turn_completion_tokens": pct(first_len),
        "first_turn_truncated_rate": round(sum(c_trunc) / len(c_trunc), 3),
        "prompt_tokens": {k: pct([r["tokens"][k] for r in records]) for k in records[0]["tokens"]} if records else {},
        "turn2_completion_tokens": pct([r["turn2_tokens"] for r in records]),
        "turn2_truncated_at_4096_rate": round(sum(r["turn2_truncated"] for r in records) / max(1, len(records)), 3),
        "turn2_total_context_code_k8": pct([r["turn2_total"] for r in records]),
        "value_chars": args.value_chars,
    }
    for budget in (1024, 1536, 2048):
        summary[f"turn2_completion_over_{budget}"] = round(
            sum(r["turn2_tokens"] > budget for r in records) / max(1, len(records)), 3)
    for ctx in (2048, 3072, 4096, 6144):
        summary[f"total_context_over_{ctx}"] = round(
            sum(r["turn2_total"] > ctx for r in records) / max(1, len(records)), 3)
    (args.output / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
