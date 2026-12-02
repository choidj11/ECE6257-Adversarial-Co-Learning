#!/usr/bin/env python3
"""Publish an LFM3 dual (coder + tester, acg_llm) GRPO run (numeric metrics only) to Weights & Biases.

Uploads: per-step numeric metrics from metrics.jsonl (coder/*, tester/*, reward/*, perf/*), in-process
held-out evals (eval/*) at their step, the frozen protocol as config (without question ids), and optionally
an external eval summary (lfm_eval_vllm.py output). No prompts, completions, tests, data or weights.

Usage: .venv-rl/bin/python scripts/publish_lfm_dual_wandb.py --run artifacts/lfm-dual-llm-full \
         --name lfm3-dual-llm-full [--eval artifacts/lfm-dual-llm128-eval]
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERF = ("seconds", "gen_seconds", "reward_seconds", "feedback_seconds", "train_seconds", "max_mem_gib",
        "device_mem_gib")


def flat(prefix, d):
    """Numeric leaves of a (possibly nested) dict as {prefix/key[/subkey]: value}."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(f"{prefix}/{k}", v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}/{k}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval", type=Path, default=None)
    ap.add_argument("--tags", default="")
    ap.add_argument("--live", action="store_true", help="run still training: hold back the newest step")
    ap.add_argument("--follow", default=None,
                    help="comma list of Slurm job ids: keep the run open and log new steps every --poll seconds "
                         "until none of the jobs is queued or running (three empty checks in a row)")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--entity", default="6257-final-proj")
    ap.add_argument("--project", default="6257-adversarial-co-training")
    args = ap.parse_args()

    from dotenv import dotenv_values
    os.environ["WANDB_API_KEY"] = dotenv_values(ROOT / ".env")["WANDB_API_KEY"]
    os.environ.setdefault("WANDB_DIR", str(ROOT / "artifacts/wandb"))
    os.environ["WANDB_MODE"] = "online"
    import wandb

    protocol = json.loads((args.run / "protocol.json").read_text())
    protocol.pop("question_ids", None)
    records, steps, final = parse(args.run)
    jobs = sorted({r["slurm_job_id"] for r in records if r.get("event") == "job_start"})
    if args.live or args.follow:
        # the newest step may still get its eval record appended; publish it on the next sync
        steps = {s: v for s, v in steps.items() if s < final}
    eval_desc = ("Code-A1 validation set, all 542 tasks (HumanEval+ 164 / MBPP+ 378), corrected harness that calls "
                 "check(candidate); eval/held64/* is Jack's 64-task subset; 1024 tokens"
                 if any("held64" in r for r in records if r.get("event") == "eval") else
                 "Jack held-out 64 (MBPP+ 36 / HumanEval+ 28), 1024 tokens; 4 HumanEval+ tasks "
                 "exceed the 128 KB sandbox limit, so the ceiling is 60/64")
    run = wandb.init(entity=args.entity, project=args.project, name=args.name, id=args.name,
                     resume="allow", job_type="train",
                     config={**protocol, "framework": "custom GRPO (TRL-equivalent loss) + vLLM 0.34.0 colocate",
                             "slurm_jobs": jobs,
                             "eval": eval_desc},
                     tags=(["lfm3", "acg_gt", "coder-only", "grpo"] if protocol.get("no_tester") else
                           ["lfm3", "acg_llm", "dual", "grpo", "black-box-tester"])
                          + [t for t in args.tags.split(",") if t])
    run.define_metric("train_step")
    run.define_metric("*", step_metric="train_step")
    # W&B's own step == training step, so the x-axis is right and a step is never logged twice
    already = wandb.Api(timeout=30).run(f"{args.entity}/{args.project}/{args.name}").lastHistoryStep \
        if run.resumed else -1
    already = -1 if already is None else already

    def push(steps):
        nonlocal already
        for s in sorted(steps):
            if s > already:
                run.log({"train_step": s, **steps[s]}, step=s)
                already = s
                for k, v in steps[s].items():  # latest eval also in the run summary
                    if k.startswith("eval/"):
                        run.summary[k] = v
        if steps:
            run.summary["training/completed_steps"] = max(already, 0)
    push(steps)
    if args.follow:
        import subprocess
        import time
        misses = 0
        while misses < 3:
            time.sleep(args.poll)
            q = subprocess.run(["squeue", "-h", "-j", args.follow], capture_output=True, text=True)
            misses = 0 if q.returncode == 0 and q.stdout.strip() else misses + 1
            _, steps, final = parse(args.run)
            push({s: v for s, v in steps.items() if s < final})
        _, steps, final = parse(args.run)
        push(steps)
    if args.eval is not None:
        for label in sorted(p.name for p in args.eval.iterdir() if (p / "summary.json").exists()):
            summ = json.loads((args.eval / label / "summary.json").read_text())
            for split in ("heldout", "train"):
                for k, v in summ[split].items():
                    if isinstance(v, (int, float)):
                        run.summary[f"eval_{label}/{split}_{k}"] = v
    run.finish()
    print(f"published through step {already} to {args.entity}/{args.project}/{args.name}")



def parse(run_dir):
    records = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    steps = {}
    for r in records:
        ev = r.get("event")
        if ev == "resume_from":  # a resumed job redoes the steps after its checkpoint: drop the abandoned ones
            steps = {s: v for s, v in steps.items() if s <= r["step"]}
            continue
        if ev == "step":
            d = steps.setdefault(r["step"], {})
            for part in ("coder", "tester", "feedback"):
                if isinstance(r.get(part), dict):
                    d.update(flat(part, r[part]))
            d.update({f"perf/{k}": r[k] for k in PERF if k in r})
            d.update({f"reward/{k}": v for k, v in r.items() if k not in PERF and k not in (
                "event", "step", "time", "coder", "tester", "feedback", "micro_batch")
                and isinstance(v, (int, float))})
        elif ev == "eval":
            steps.setdefault(r["step"], {}).update(flat("eval", {k: v for k, v in r.items()
                                                                 if k not in ("event", "step", "time", "per_task")}))
    final = max((s for s in steps if any(k.startswith("coder/") for k in steps[s])), default=0)
    return records, steps, final



if __name__ == "__main__":
    main()
