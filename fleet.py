#!/usr/bin/env python3
"""Run a fleet of plain CUDA allocation workloads (cudawl.py) with random start
times and lifetimes, and snapshot GPU physical memory every --interval seconds.

Each snapshot pauses every running workload (frag_hook protocol), dumps VRAM,
reads the GPU page tables, attributes them to workloads and records global free
fragmentation and per-workload contiguity (multi_tenant.py's record()).

  .venv/bin/python fleet.py --n 100 --window 5400 --interval 180 --outdir mt_out/fleet100
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import multi_tenant as mt

HERE = os.path.dirname(os.path.abspath(__file__))


def schedule(n, window, seed):
    """(name, start_s, argv) for n workloads, sorted by start time."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        start = rng.uniform(0, 0.8 * window)
        life = min(math.exp(rng.uniform(math.log(60), math.log(1800))), window - start)
        kind = rng.choices(["model", "churn", "phased"], weights=[40, 35, 25])[0]
        a = ["--profile", kind, "--life", f"{life:.0f}", "--seed", str(i),
             "--op-sleep", f"{rng.uniform(0.02, 0.2):.3f}"]
        if kind == "model":
            a += ["--eager-mib", f"{rng.uniform(100, 800):.0f}", "--budget-mib", f"{rng.uniform(30, 300):.0f}"]
        elif kind == "churn":
            a += ["--budget-mib", f"{rng.uniform(50, 500):.0f}", "--min-mib", "1",
                  "--max-mib", f"{rng.choice([16, 64, 256])}"]
        else:
            a += ["--budget-mib", f"{rng.uniform(100, 600):.0f}", "--min-mib", "1",
                  "--max-mib", f"{rng.choice([32, 128, 256])}"]
        out.append((f"w{i:03d}_{kind}", start, a))
    return sorted(out, key=lambda t: t[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--window", type=float, default=5400, help="seconds; starts fall in the first 80%%")
    ap.add_argument("--interval", type=float, default=180)
    ap.add_argument("--pause-timeout", type=float, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default="mt_out/fleet")
    args = ap.parse_args()

    outdir = os.path.abspath(args.outdir)
    mt_dir = os.path.join(outdir, "rendezvous")
    os.makedirs(mt_dir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "logs"), exist_ok=True)
    plan = schedule(args.n, args.window, args.seed)
    order = [n for n, _, _ in plan]
    with open(os.path.join(outdir, "schedule.json"), "w") as f:
        json.dump({"argv": sys.argv, "workloads": [{"name": n, "start_s": s, "args": a} for n, s, a in plan]},
                  f, indent=1)

    env = dict(os.environ, MT_DIR=mt_dir)
    procs, logs, epoch = {}, [], 0
    pending = list(plan)
    t0 = time.time()
    next_snap = t0 + args.interval
    try:
        while time.time() - t0 < args.window and (pending or any(p.poll() is None for p in procs.values())):
            now = time.time() - t0
            while pending and pending[0][1] <= now:
                name, _, a = pending.pop(0)
                log = open(os.path.join(outdir, "logs", f"{name}.log"), "w")
                logs.append(log)
                procs[name] = subprocess.Popen(["/usr/bin/python3", os.path.join(HERE, "cudawl.py"),
                                                "--tenant", name, *a],
                                               cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
                running = sum(p.poll() is None for p in procs.values())
                print(f"[{now:6.0f}s] launched {name} ({running} running)", flush=True)
            if time.time() >= next_snap:
                epoch += 1
                live = {n: p for n, p in procs.items() if p.poll() is None}
                try:
                    mt.snapshot(mt_dir, outdir, epoch, live, args.pause_timeout, mt.dpt.VRAM_SIZE, order)
                except Exception as e:
                    print(f"snapshot {epoch} skipped: {e}", file=sys.stderr, flush=True)
                next_snap = time.time() + args.interval
            time.sleep(0.5)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        deadline = time.time() + 20
        for p in procs.values():
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()
        for log in logs:
            log.close()
    print(f"done: {len(procs)} launched, {epoch} snapshots, results in {outdir}", flush=True)


if __name__ == "__main__":
    main()
