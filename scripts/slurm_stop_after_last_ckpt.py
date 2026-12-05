#!/usr/bin/env python3
"""End a running lfm_dual_grpo_llm.py job right after its last checkpoint that fits in the time limit.

For jobs started before --deadline-margin existed. After each checkpoint, it estimates the time to the next
save point: steps x recent seconds per step, plus evals on the way, a checkpoint and a margin. If that is more
than the job has left, the job is cancelled, so no steps are trained twice after a resume (a dependent
afterany job then starts right away).

Usage: nohup python3 scripts/slurm_stop_after_last_ckpt.py --job 7546911 --run artifacts/RUN > LOG 2>&1 &
"""
import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=10.0, help="minutes of slack")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
    metrics = args.run / "metrics.jsonl"
    seen = None
    while True:
        state = sh("sacct", "-j", args.job, "-X", "-n", "-o", "State").split()
        state = state[0] if state else ""
        if state and state not in ("PENDING", "RUNNING"):
            print(f"{datetime.now():%F %T} job {args.job} {state}; exiting", flush=True)
            return
        if state != "RUNNING" or not metrics.exists():
            time.sleep(args.poll)
            continue
        ev = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        job_ev = [i for i, e in enumerate(ev) if e["event"] == "job_start" and str(e.get("slurm_job_id")) == args.job]
        if not job_ev:
            time.sleep(args.poll)
            continue
        ev = ev[job_ev[-1]:]
        ckpts = [e for e in ev if e["event"] == "checkpoint"]
        setup = [e for e in ev if e["event"] == "setup_done"]
        if not ckpts or not setup or ckpts[-1]["step"] == seen:
            time.sleep(args.poll)
            continue
        s = seen = ckpts[-1]["step"]
        later = [x for x in setup[-1]["save_at"] if x > s]
        if not later:
            print(f"{datetime.now():%F %T} checkpoint {s}: no later save point; exiting", flush=True)
            return
        nxt = later[0]
        steps = [e["seconds"] for e in ev if e["event"] == "step"][-100:]
        evals = [e for e in ev if e["event"] == "eval" and e.get("step", 0) > 0]
        eval_s = max([e.get("seconds", 300) for e in evals] or [300])
        every = 200
        n_evals = sum(1 for x in range(s + 1, nxt + 1) if x % every == 0)
        need = (nxt - s) * (sum(steps) / len(steps)) + n_evals * eval_s + 120 + 60 * args.margin
        end = datetime.strptime(sh("squeue", "-h", "-j", args.job, "-o", "%e"), "%Y-%m-%dT%H:%M:%S").timestamp()
        left = end - time.time()
        print(f"{datetime.now():%F %T} checkpoint {s}: next save {nxt} needs {need / 3600:.2f} h, "
              f"{left / 3600:.2f} h left", flush=True)
        if need > left:
            print(f"{datetime.now():%F %T} cancelling job {args.job} after checkpoint {s}", flush=True)
            sh("scancel", args.job)
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
