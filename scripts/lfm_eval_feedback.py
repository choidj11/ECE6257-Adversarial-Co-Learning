#!/usr/bin/env python3
"""Two-turn evaluation with tester feedback on the full Code-A1 validation set (542 tasks).

Turn 1 is the standard eval (lfm_eval_full_val.py): the coder answers the benchmark prompt, greedy and 8 samples
(T 0.7, top-p 0.95, 1024 tokens). A tester then writes 8 test sets per task (same black-box prompt as training,
T 0.7). As in training, every tester test is validated against the task's GT solution and its expected value is
re-filled from it (Code-A1 reward.evaluate). A turn-1 code that is valid and fails at least one valid tester test
is "flagged"; the coder gets one more turn with

    tests: the failing tests (call, expected, actual), exactly the training feedback format (first k = 8,
           dropped until the prompt fits 2048 tokens), completion budget 4096;
    blind: the same flagged codes with a generic "may contain bugs, fix it" message (no test information).

Codes that are not flagged keep their turn-1 answer. Everything is scored with the real benchmark tests
(check(candidate)). Every coder is crossed with every tester, so coder skill (using feedback) and tester skill
(flagging wrong code) can be separated; the blind condition is run with each coder's own tester.

Usage: lfm_eval_feedback.py --model dual=CODER_DIR,TESTER_DIR --model fb=CODER_DIR,TESTER_DIR --output-dir DIR
Output: summary.json (per condition: all / humanevalplus / mbppplus / held64) and records.jsonl (per code).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lfm3_dual_baseline import extract_code
from lfm3_passk_eval import pass_at_k
from lfm_dual_grpo_llm import TESTER_SYSTEM, TESTER_USER
from lfm3_dual_baseline import isolated_run
from lfm_eval_full_val import all_rows, run
from lfm_grpo_gt import A1, MODEL

N_SETS = 8          # tester test sets per task (as in training)
K = 8               # failing tests shown
PROMPT_MAX = 2048   # feedback prompt budget (as in training)
TURN2_TOKENS = 4096

# Keep the feedback prompt identical to Tianyou's two-turn evaluation. These
# helpers are local because Jack's training branch predates that implementation.
FEEDBACK_HEAD = "Your code failed the following test cases:\n\n"
FEEDBACK_TAIL = ("\nFix the code so that it satisfies the question and passes these tests. "
                 "Output the complete corrected function in one ```python ... ``` code block.")
BLIND_TEXT = ("Your code may contain bugs. Review it against the question and fix any mistakes. "
              "Output the complete corrected function in one ```python ... ``` code block.")
_MARK = "__FB__"


def _clip(s, n):
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more chars]"


def actual_results(code, calls, value_chars=300, timeout=10):
    lines = [code]
    for k, call in enumerate(calls):
        lines += ["try:",
                  f"    _r = repr({call})",
                  f"    print({_MARK!r} + '{k}:ok:' + _r[:{value_chars + 50}].replace(chr(10), ' '), flush=True)",
                  "except BaseException as _e:",
                  f"    print({_MARK!r} + '{k}:err:' + (type(_e).__name__ + ': ' + str(_e))[:{value_chars + 50}]"
                  ".replace(chr(10), ' '), flush=True)"]
    _, out = isolated_run("\n".join(lines), timeout=timeout, max_bytes=4 * 1024 * 1024, tail=None)
    res = {}
    for line in out.splitlines():
        if line.startswith(_MARK):
            k, kind, val = line[len(_MARK):].split(":", 2)
            res[int(k)] = (kind, val)
    for k in range(len(calls)):
        res.setdefault(k, ("err", "timed out" if out == "timeout" else "no result (process crashed or timed out)"))
    return res


def feedback_text(items, value_chars=300):
    parts = []
    for it in items:
        got = (f"returned {_clip(it['got'], value_chars)}" if it["kind"] == "ok"
               else f"raised {_clip(it['got'], value_chars)}")
        parts.append(f"Test: {_clip(it['test'], 2 * value_chars)}\nExpected: {_clip(it['expected'], value_chars)}\n"
                     f"Got: {got}\n")
    return FEEDBACK_HEAD + "\n".join(parts) + FEEDBACK_TAIL


def gt_code(r):
    code = r["GT_code"]
    if not code.lstrip().startswith(("def", "import", "from", "class")):
        code = r["extra_info"]["function_declaration"] + code
    return code


def tester_messages(r):
    return [{"role": "system", "content": TESTER_SYSTEM},
            {"role": "user", "content": TESTER_USER.format(question=r["description"],
                                                           signature=r["extra_info"]["function_declaration"])}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=coder_dir,tester_dir")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke test)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--include-blind", action="store_true", help="also score the generic repair control")
    ap.add_argument("--blind-only", action="store_true", help="score only generic repair on tester-flagged codes")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models = {}
    for spec in args.model:
        name, paths = spec.split("=", 1)
        c, t = paths.split(",")
        models[name] = {"coder": c, "tester": t}

    rows, held = all_rows()
    rows = rows[:args.limit] if args.limit else rows
    P, S = len(rows), args.samples
    pool = ThreadPoolExecutor(args.workers)
    gts = [gt_code(r) for r in rows]
    gt_ok = list(pool.map(lambda i: run(rows[i], gts[i]), range(P)))
    print(f"GT solvable: {sum(gt_ok)}/{P}", flush=True)

    from vllm import LLM, SamplingParams
    mem = round(0.88 / (2 * len(models)), 3)
    eng = {}
    for name, m in models.items():
        for role in ("coder", "tester"):
            eng[(name, role)] = LLM(model=m[role], tokenizer=str(MODEL), dtype="bfloat16", seed=2026,
                                    max_model_len=8192, gpu_memory_utilization=mem, trust_remote_code=True)
    tok = eng[(next(iter(models)), "coder")].get_tokenizer()
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    ntok = lambda msgs: len(tok(render(msgs), add_special_tokens=False)["input_ids"])

    # ---- turn 1 (coders) and test sets (testers)
    first = {}   # name -> list over tasks of [greedy text, sample texts...] and truncation flags
    for name in models:
        llm = eng[(name, "coder")]
        prompts = [render(r["prompt"]) for r in rows]
        g = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
        s = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024, n=S, seed=2026))
        first[name] = [[g[i].outputs[0].text] + [o.text for o in s[i].outputs] for i in range(P)]
    tests = {}
    for name in models:
        t = eng[(name, "tester")].generate([render(tester_messages(r)) for r in rows],
                                           SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024,
                                                          n=N_SETS, seed=2026))
        tests[name] = A1.extract_testcase_from_response([o.text for ro in t for o in ro.outputs])[0]

    V = S + 1  # codes per task: index 0 greedy, 1..S samples
    codes1, pass1 = {}, {}
    for name in models:
        codes1[name] = [extract_code(x) for i in range(P) for x in first[name][i]]
        a1_codes = A1.extract_code_from_response([x for i in range(P) for x in first[name][i]])[0]
        codes1[name + "/a1"] = a1_codes
        pass1[name] = list(pool.map(lambda k: run(rows[k // V], codes1[name][k]), range(P * V)))
        print(f"{name} turn-1 greedy {sum(pass1[name][i * V] for i in range(P)) / P:.3f}", flush=True)

    # ---- flag codes with each tester (training procedure: code x N_SETS grid against GT-validated tests)
    def flag(cname, tname):
        cds = codes1[cname + "/a1"]
        grid = [tests[tname][(k // V) * N_SETS + j] for k in range(P * V) for j in range(N_SETS)]
        gtl = [gts[k // V] for k in range(P * V)]
        res = A1.evaluate(cds, grid, gtl, [], [])
        valid, valid_tests, gen_failed = res[0], res[1], res[15]
        out = []
        for k in range(P * V):
            from collections import Counter
            cnt = Counter(tc for j in range(N_SETS) for tc in gen_failed[k * N_SETS + j])
            failing = [tc for tc, _ in cnt.most_common()]
            nvalid = sum(len(valid_tests[k * N_SETS + j]) for j in range(N_SETS))
            out.append({"valid": bool(valid[k]), "valid_tests": nvalid,
                        "failing": failing if valid[k] else []})
        return out

    def feedback_prompt(k, cname, failing):
        row = rows[k // V]
        code = codes1[cname + "/a1"][k]
        failed = []
        for tc in failing:
            call, exp = A1.extract_calls_answers(tc)
            if call:
                failed.append((tc, call, exp))
            if len(failed) == K:
                break
        if not failed:
            return None, 0
        res = actual_results(code, [c for _, c, _ in failed])
        items = [{"test": tc, "expected": e, "kind": res[j][0], "got": res[j][1]} for j, (tc, _, e) in enumerate(failed)]
        base = row["prompt"] + [{"role": "assistant", "content": f"```python\n{code}\n```"}]
        for kk in range(len(items), 0, -1):
            msgs = base + [{"role": "user", "content": feedback_text(items[:kk])}]
            if ntok(msgs) <= PROMPT_MAX:
                return msgs, kk
        return None, 0

    def blind_prompt(k, cname):
        code = codes1[cname + "/a1"][k]
        return rows[k // V]["prompt"] + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                                         {"role": "user", "content": BLIND_TEXT}]

    conditions = [] if args.blind_only else [(c, t, "tests") for c in models for t in models]
    if args.include_blind or args.blind_only:
        conditions += [(c, c, "blind") for c in models]
    flags = {(c, t): flag(c, t) for c in models for t in models}
    summary, records = {"models": models, "gt_solvable": sum(gt_ok), "tasks": P, "samples": S,
                        "tester_sets": N_SETS, "k": K, "turn2_tokens": TURN2_TOKENS, "conditions": {}}, []
    for cname, tname, mode in conditions:
        fl = flags[(cname, tname)]
        idx = [k for k in range(P * V) if fl[k]["failing"]]
        if mode == "tests":
            built = list(pool.map(lambda k: (k, *feedback_prompt(k, cname, fl[k]["failing"])), idx))
            built = [b for b in built if b[1] is not None]
        else:
            built = [(k, blind_prompt(k, cname), 0) for k in idx]
        greedy_b = [b for b in built if b[0] % V == 0]
        samp_b = [b for b in built if b[0] % V != 0]
        llm = eng[(cname, "coder")]
        outs = {}
        if greedy_b:
            o = llm.generate([render(b[1]) for b in greedy_b], SamplingParams(temperature=0.0, max_tokens=TURN2_TOKENS))
            outs.update({b[0]: x.outputs[0] for b, x in zip(greedy_b, o)})
        if samp_b:
            o = llm.generate([render(b[1]) for b in samp_b],
                             SamplingParams(temperature=0.7, top_p=0.95, max_tokens=TURN2_TOKENS, seed=2026))
            outs.update({b[0]: x.outputs[0] for b, x in zip(samp_b, o)})
        shown = {b[0]: b[2] for b in built}
        ks = sorted(outs)
        p2 = dict(zip(ks, pool.map(lambda k: run(rows[k // V], extract_code(outs[k].text)), ks)))
        final = [p2.get(k, pass1[cname][k]) for k in range(P * V)]
        cond = f"{cname}<-{tname}:{mode}"
        for k in range(P * V):
            r = rows[k // V]
            records.append({"condition": cond, "task_id": r["extra_info"]["question_id"], "source": r["data_source"],
                            "in_held64": r["extra_info"]["question_id"] in held, "code_index": k % V,
                            "gt_pass": gt_ok[k // V], "turn1_pass": pass1[cname][k], "valid": fl[k]["valid"],
                            "valid_tester_tests": fl[k]["valid_tests"], "flagged": k in outs,
                            "shown_tests": shown.get(k, 0), "turn2_pass": p2.get(k),
                            "turn2_tokens": len(outs[k].token_ids) if k in outs else None,
                            "turn2_truncated": (outs[k].finish_reason == "length") if k in outs else None,
                            "final_pass": final[k]})
        summary["conditions"][cond] = summarize([x for x in records if x["condition"] == cond], S)
        print(cond, json.dumps(summary["conditions"][cond]["all"]), flush=True)

    (args.output_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def split_stats(recs, S):
    import statistics
    tasks = {}
    for r in recs:
        tasks.setdefault(r["task_id"], []).append(r)
    T = len(tasks)
    g = [x for t in tasks.values() for x in t if x["code_index"] == 0]
    s = [x for t in tasks.values() for x in t if x["code_index"] != 0]
    fl = [x for x in recs if x["flagged"]]
    wrong = [x for x in recs if not x["turn1_pass"]]
    right = [x for x in recs if x["turn1_pass"]]
    fw = [x for x in fl if not x["turn1_pass"]]
    fr = [x for x in fl if x["turn1_pass"]]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    return {
        "tasks": T,
        "greedy_turn1": mean([x["turn1_pass"] for x in g]),
        "greedy_final": mean([x["final_pass"] for x in g]),
        "sampled_turn1": mean([x["turn1_pass"] for x in s]),
        "sampled_final": mean([x["final_pass"] for x in s]),
        "pass_at_8_turn1": mean([pass_at_k(S, sum(x["turn1_pass"] for x in t if x["code_index"]), 8) for t in tasks.values()]),
        "pass_at_8_final": mean([pass_at_k(S, sum(x["final_pass"] for x in t if x["code_index"]), 8) for t in tasks.values()]),
        # tester side: how well flagging separates wrong from right turn-1 code
        "flag_rate": mean([x["flagged"] for x in recs]),
        "flag_recall_wrong": mean([x["flagged"] for x in wrong]),      # wrong codes that got feedback
        "flag_false_alarm": mean([x["flagged"] for x in right]),       # right codes that got feedback
        "flag_precision": mean([not x["turn1_pass"] for x in fl]),
        # coder side: what the second turn does with the feedback
        "fix_rate": mean([x["turn2_pass"] for x in fw]),               # flagged wrong -> right
        "break_rate": mean([not x["turn2_pass"] for x in fr]),         # flagged right -> wrong
        "flagged_wrong": len(fw), "flagged_right": len(fr),
        "turn2_tokens_p50": statistics.median([x["turn2_tokens"] for x in fl]) if fl else None,
        "turn2_truncated": mean([x["turn2_truncated"] for x in fl]),
    }


def summarize(recs, S):
    out = {"all": split_stats(recs, S), "held64": split_stats([r for r in recs if r["in_held64"]], S)}
    for src in sorted({r["source"] for r in recs}):
        out[src] = split_stats([r for r in recs if r["source"] == src], S)
    return out


if __name__ == "__main__":
    main()
