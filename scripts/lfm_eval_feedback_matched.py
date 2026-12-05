#!/usr/bin/env python3
"""Controlled follow-ups to the two-turn feedback eval (lfm_eval_feedback.py), with one fixed tester.

Experiment A, same wrong code ("cross"): every coder writes turn-1 code (greedy + S samples, as in
lfm_eval_full_val.py); the tester flags it exactly as in lfm_eval_feedback.py. Each source coder's flagged codes,
with their feedback prompt built once, form a pool. Every coder ("fixer") then gets the SAME pool, so fix and
break rates of different fixers are measured on identical code and identical feedback. The diagonal
(source == fixer) reproduces the earlier eval.

Experiment B, compute-matched baselines ("self"): for each coder's own flagged codes, compare
    feedback          turn 2 with the failing tests (the earlier result)
    resample-1        replace the flagged code by one fresh turn-1 sample (no information)
    feedback+select   keep turn 2 only if it passes at least as large a share of the tester's tests as turn 1
    resample-m+select best of {turn-1 code, m fresh samples} by share of tester tests passed (m = 1, 2, M)
Ties go to the newer candidate. Fresh samples use T 0.7, top-p 0.95, 1024 tokens, also for greedy turn-1 codes.
Generated tokens per flagged code are reported, since a feedback turn is longer than a fresh sample.

All scores use the real benchmark tests (check(candidate)), which no model sees.
Usage: lfm_eval_feedback_matched.py --coder dual=DIR --coder fb=DIR --tester DIR --output-dir DIR
Output: summary.json, cross.jsonl / self.jsonl (one row per flagged code), turn1.jsonl (one row per code).
"""
import argparse
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lfm3_dual_baseline import extract_code
from lfm3_passk_eval import pass_at_k
from lfm_dual_grpo_llm import actual_results, feedback_text
from lfm_eval_feedback import K, N_SETS, PROMPT_MAX, TURN2_TOKENS, gt_code, tester_messages
from lfm_eval_full_val import all_rows, run
from lfm_grpo_gt import A1, MODEL

BOOT = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", action="append", required=True, help="name=coder_dir")
    ap.add_argument("--tester", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--resample-m", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke test)")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    coders = dict(s.split("=", 1) for s in args.coder)
    names = list(coders)

    rows, held = all_rows()
    rows = rows[:args.limit] if args.limit else rows
    P, S, M = len(rows), args.samples, args.resample_m
    V = S + 1  # codes per task: index 0 greedy, 1..S samples
    pool = ThreadPoolExecutor(args.workers)
    pmap = lambda f, xs: list(pool.map(f, xs))
    gts = [gt_code(r) for r in rows]
    gt_ok = pmap(lambda i: run(rows[i], gts[i]), range(P))
    print(f"GT solvable: {sum(gt_ok)}/{P}", flush=True)

    # Tester test sets (once, shared by every coder), in a child process that exits afterwards: a tester engine
    # kept alive next to the coders grew to 46-54 GiB, far over its share, and caused OOMs (jobs 7544423, 7570490).
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as px:
        test_texts = px.submit(gen_test_texts, args.tester, [tester_messages(r) for r in rows], N_SETS).result()
    tests = A1.extract_testcase_from_response(test_texts)[0]

    from vllm import LLM, SamplingParams
    mem = round(0.72 / len(names), 3)
    mk = lambda path: LLM(model=path, tokenizer=str(MODEL), dtype="bfloat16", seed=2026, max_model_len=8192,
                          gpu_memory_utilization=mem, trust_remote_code=True)
    eng = {n: mk(coders[n]) for n in names}
    tok = eng[names[0]].get_tokenizer()
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    ntok = lambda msgs: len(tok(render(msgs), add_special_tokens=False)["input_ids"])
    samp = lambda tokens, n=1: SamplingParams(temperature=0.7, top_p=0.95, max_tokens=tokens, n=n, seed=2026)

    def tester_score(texts, tidx):
        """Per response: (valid, share of valid tester tests passed, failing tests most frequent first)."""
        if not texts:
            return []
        cds = A1.extract_code_from_response(texts)[0]
        grid = [tests[ti * N_SETS + j] for ti in tidx for j in range(N_SETS)]
        res = A1.evaluate(cds, grid, [gts[ti] for ti in tidx], [], [])
        valid, passed, total, failed = res[0], res[7], res[8], res[15]
        out = []
        for i in range(len(cds)):
            sl = range(i * N_SETS, (i + 1) * N_SETS)
            tot = sum(total[x] for x in sl)
            frac = sum(passed[x] for x in sl) / tot if (valid[i] and tot) else None
            cnt = Counter(tc for x in sl for tc in failed[x])
            out.append((bool(valid[i]), frac, [tc for tc, _ in cnt.most_common()] if valid[i] else [], cds[i]))
        return out

    # ---- turn 1 for every coder, scored by real tests and by the tester
    text1, pass1, score1 = {}, {}, {}
    for n in names:
        prompts = [render(r["prompt"]) for r in rows]
        g = eng[n].generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
        s = eng[n].generate(prompts, samp(1024, S))
        text1[n] = [x for i in range(P) for x in [g[i].outputs[0].text] + [o.text for o in s[i].outputs]]
        pass1[n] = pmap(lambda k: run(rows[k // V], extract_code(text1[n][k])), range(P * V))
        score1[n] = tester_score(text1[n], [k // V for k in range(P * V)])
        print(f"{n}: turn-1 greedy {sum(pass1[n][::V]) / P:.3f}", flush=True)

    def feedback_prompt(k, src):
        valid, _, failing, code = score1[src][k]
        failed = []
        for tc in failing:
            call, exp = A1.extract_calls_answers(tc)
            if call:
                failed.append((tc, call, exp))
            if len(failed) == K:
                break
        if not valid or not failed:
            return None
        res = actual_results(code, [c for _, c, _ in failed])
        items = [{"test": tc, "expected": e, "kind": res[j][0], "got": res[j][1]} for j, (tc, _, e) in enumerate(failed)]
        base = rows[k // V]["prompt"] + [{"role": "assistant", "content": f"```python\n{code}\n```"}]
        for kk in range(len(items), 0, -1):
            msgs = base + [{"role": "user", "content": feedback_text(items[:kk])}]
            if ntok(msgs) <= PROMPT_MAX:
                return msgs
        return None

    pools = {}  # src -> {k: feedback messages}
    for src in names:
        idx = [k for k in range(P * V) if score1[src][k][2]]
        built = pmap(lambda k: (k, feedback_prompt(k, src)), idx)
        pools[src] = {k: m for k, m in built if m is not None}
        print(f"{src}: {len(pools[src])} flagged codes", flush=True)

    def generate(llm, ks, msgs_of, tokens):
        """Greedy turn-1 codes get a greedy turn, sampled ones a sampled turn (as in lfm_eval_feedback.py)."""
        out = {}
        for greedy in (True, False):
            sel = [k for k in ks if (k % V == 0) == greedy]
            if sel:
                sp = SamplingParams(temperature=0.0, max_tokens=tokens) if greedy else samp(tokens)
                o = llm.generate([render(msgs_of(k)) for k in sel], sp)
                out.update({k: x.outputs[0] for k, x in zip(sel, o)})
        return out

    # ---- experiment A: every fixer on every source pool
    cross = []
    turn2 = {}  # (src, fixer) -> {k: output}
    for src in names:
        ks = sorted(pools[src])
        for fx in names:
            o = generate(eng[fx], ks, lambda k: pools[src][k], TURN2_TOKENS)
            turn2[(src, fx)] = o
            p2 = pmap(lambda k: run(rows[k // V], extract_code(o[k].text)), ks)
            for k, p in zip(ks, p2):
                cross.append(rec(rows, held, k, V) | {"src": src, "fixer": fx, "turn1_pass": pass1[src][k],
                                                      "turn2_pass": p, "turn2_tokens": len(o[k].token_ids),
                                                      "turn2_truncated": o[k].finish_reason == "length"})
            print(f"cross {src}->{fx}: done", flush=True)

    # ---- experiment B: feedback vs fresh samples on each coder's own pool
    selfrecs = []
    for n in names:
        ks = sorted(pools[n])
        if not ks:
            continue
        fb = turn2[(n, n)]
        fresh = eng[n].generate([render(rows[k // V]["prompt"]) for k in ks], samp(1024, M))
        ftext = [[x.text for x in fresh[i].outputs] for i in range(len(ks))]
        ftoks = [[len(x.token_ids) for x in fresh[i].outputs] for i in range(len(ks))]
        fpass = pmap(lambda i: [run(rows[ks[i] // V], extract_code(x)) for x in ftext[i]], range(len(ks)))
        fbpass = {r["code"]: r["turn2_pass"] for r in cross if r["src"] == n and r["fixer"] == n}
        sc = tester_score([fb[k].text for k in ks] + [x for f in ftext for x in f],
                          [k // V for k in ks] + [k // V for k in ks for _ in range(M)])
        frac = lambda s: s[1] if s[1] is not None else -1.0
        for i, k in enumerate(ks):
            selfrecs.append(rec(rows, held, k, V) | {
                "coder": n, "turn1_pass": pass1[n][k], "turn1_frac": frac(score1[n][k]),
                "fb_pass": fbpass[k], "fb_frac": frac(sc[i]), "fb_tokens": len(fb[k].token_ids),
                "fresh_pass": fpass[i], "fresh_frac": [frac(x) for x in sc[len(ks) + i * M:len(ks) + (i + 1) * M]],
                "fresh_tokens": ftoks[i]})
        print(f"self {n}: done", flush=True)

    turn1 = [rec(rows, held, k, V) | {"coder": n, "turn1_pass": pass1[n][k], "flagged": k in pools[n]}
             for n in names for k in range(P * V)]
    summary = {"coders": coders, "tester": args.tester, "tasks": P, "samples": S, "resample_m": M,
               "gt_solvable": sum(gt_ok), "cross": summarize_cross(cross, names, P * V),
               "self": summarize_self(selfrecs, turn1, names, S, M)}
    for name, data in (("cross.jsonl", cross), ("self.jsonl", selfrecs), ("turn1.jsonl", turn1)):
        (args.output_dir / name).write_text("".join(json.dumps(r) + "\n" for r in data))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def gen_test_texts(tester_path, messages, n_sets):
    """N_SETS tester samples per task (T 0.7, as in training); runs in its own process."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=tester_path, tokenizer=str(MODEL), dtype="bfloat16", seed=2026, max_model_len=8192,
              gpu_memory_utilization=0.8, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for m in messages]
    out = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024, n=n_sets, seed=2026))
    return [o.text for ro in out for o in ro.outputs]


def rec(rows, held, k, V):
    r = rows[k // V]
    qid = r["extra_info"]["question_id"]
    return {"task_id": qid, "source": r["data_source"], "in_held64": qid in held, "code": k, "code_index": k % V}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def boot_ratio_diff(recs, num_a, num_b, den, iters=BOOT, seed=2026):
    """Paired cluster bootstrap over tasks of sum(num_a)/sum(den) - sum(num_b)/sum(den); returns [lo, hi] 95%."""
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    agg = [(sum(map(num_a, v)), sum(map(num_b, v)), sum(map(den, v))) for v in by.values()]
    rng, diffs = random.Random(seed), []
    for _ in range(iters):
        s = [agg[rng.randrange(len(agg))] for _ in agg]
        d = sum(x[2] for x in s)
        if d:
            diffs.append((sum(x[0] for x in s) - sum(x[1] for x in s)) / d)
    diffs.sort()
    return [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]] if diffs else None


def summarize_cross(cross, names, n_codes):
    out = {}
    for src in names:
        rs = [r for r in cross if r["src"] == src]
        wrong = {r["code"] for r in rs if not r["turn1_pass"]}
        right = {r["code"] for r in rs if r["turn1_pass"]}
        pool = {"flagged_wrong": len(wrong), "flagged_right": len(right), "fixers": {}, "fix_rate_diff_ci": {}}
        by_fx = {fx: {r["code"]: r for r in rs if r["fixer"] == fx} for fx in names}
        for fx in names:
            d = by_fx[fx]
            fixed = sum(d[k]["turn2_pass"] for k in wrong)
            broken = sum(not d[k]["turn2_pass"] for k in right)
            pool["fixers"][fx] = {
                "fix_rate": fixed / len(wrong) if wrong else None,
                "break_rate": broken / len(right) if right else None,
                "fixed": fixed, "broken": broken,
                "net_gain_pp": 100 * (fixed - broken) / n_codes,  # change in per-code accuracy of the source coder
                "turn2_tokens_p50": statistics.median(r["turn2_tokens"] for r in d.values()) if d else None,
                "turn2_truncated": mean(r["turn2_truncated"] for r in d.values()),
                "by_source": {s: {"fix_rate": mean(d[k]["turn2_pass"] for k in wrong if d[k]["source"] == s),
                                  "break_rate": mean(not d[k]["turn2_pass"] for k in right if d[k]["source"] == s)}
                              for s in sorted({r["source"] for r in rs})}}
        for a in names:
            for b in names:
                if a < b and wrong:
                    w = [{"task_id": by_fx[a][k]["task_id"], "a": by_fx[a][k]["turn2_pass"],
                          "b": by_fx[b][k]["turn2_pass"]} for k in wrong]
                    ci = boot_ratio_diff(w, lambda r: r["a"], lambda r: r["b"], lambda r: 1)
                    pool["fix_rate_diff_ci"][f"{a}-{b}"] = {
                        "diff": pool["fixers"][a]["fix_rate"] - pool["fixers"][b]["fix_rate"], "ci95": ci}
        out[src] = pool
    return out


def choose(cands):
    """cands: list of (tester frac, real pass), first is the turn-1 code. Highest frac wins; ties to the newest."""
    best = 0
    for i in range(1, len(cands)):
        if cands[i][0] >= cands[best][0]:
            best = i
    return cands[best][1]


def summarize_self(selfrecs, turn1, names, S, M):
    ms = sorted({1, 2, M})
    out = {}
    for n in names:
        rs = [r for r in selfrecs if r["coder"] == n]
        conds = {
            "feedback": lambda r: (r["fb_pass"], r["fb_tokens"]),
            "resample-1": lambda r: (r["fresh_pass"][0], r["fresh_tokens"][0]),
            "feedback+select": lambda r: (choose([(r["turn1_frac"], r["turn1_pass"]), (r["fb_frac"], r["fb_pass"])]),
                                          r["fb_tokens"]),
        }
        for m in ms:
            conds[f"resample-{m}+select"] = (lambda m: lambda r: (
                choose([(r["turn1_frac"], r["turn1_pass"])] + list(zip(r["fresh_frac"][:m], r["fresh_pass"][:m]))),
                sum(r["fresh_tokens"][:m])))(m)
        final = {c: {r["code"]: f(r) for r in rs} for c, f in conds.items()}
        base = {r["code"]: r for r in turn1 if r["coder"] == n}
        res = {}
        for c, fin in final.items():
            def p(k):
                return fin[k][0] if k in fin else base[k]["turn1_pass"]
            tasks = {}
            for k, r in base.items():
                tasks.setdefault(r["task_id"], []).append(k)
            wrong = [r for r in rs if not r["turn1_pass"]]
            right = [r for r in rs if r["turn1_pass"]]
            res[c] = {
                "fix_rate": mean(fin[r["code"]][0] for r in wrong),
                "break_rate": mean(not fin[r["code"]][0] for r in right),
                "greedy_final": mean(p(k) for k in base if base[k]["code_index"] == 0),
                "sampled_final": mean(p(k) for k in base if base[k]["code_index"] != 0),
                "pass_at_8_final": mean(pass_at_k(S, sum(p(k) for k in ks if base[k]["code_index"]), 8)
                                        for ks in tasks.values()),
                "tokens_per_flagged_mean": mean(fin[r["code"]][1] for r in rs),
            }
            if c != "feedback":
                w = [{"task_id": r["task_id"], "a": final["feedback"][r["code"]][0], "b": fin[r["code"]][0]}
                     for r in rs]
                # feedback minus this condition, in pp of all codes of the coder (greedy and samples together)
                res[c]["feedback_minus_this_pp"] = 100 * (mean(x["a"] for x in w) - mean(x["b"] for x in w)) * len(rs) / len(base)
                res[c]["feedback_minus_this_pp_ci95"] = [
                    100 * x * len(rs) / len(base) for x in
                    (boot_ratio_diff(w, lambda r: r["a"], lambda r: r["b"], lambda r: 1) or [0, 0])]
        out[n] = {"flagged_wrong": sum(not r["turn1_pass"] for r in rs),
                  "flagged_right": sum(r["turn1_pass"] for r in rs),
                  "greedy_turn1": mean(r["turn1_pass"] for r in base.values() if r["code_index"] == 0),
                  "sampled_turn1": mean(r["turn1_pass"] for r in base.values() if r["code_index"] != 0),
                  "conditions": res}
    return out


if __name__ == "__main__":
    main()
