"""Synthetic allocation-churn tenant: no model, just random tensor lifetimes.

Keeps a live set of tensors under --budget-mib. Each step either allocates a
tensor (log-uniform size between --min-mib and --max-mib) or frees a random
live one, and occasionally calls empty_cache() so freed segments really go back
to the driver (that is what makes other tenants' pages land in the holes).

  python churn.py --budget-mib 1024 --steps 2000
  python multi_tenant.py --tenant churn:"churn.py --budget-mib 1024"
"""
import argparse
import math
import random
import time

import torch

from frag_hook import Tenant

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--seconds", type=float, default=0, help="also stop after this many seconds (0 = no limit)")
ap.add_argument("--budget-mib", type=float, default=1024)
ap.add_argument("--min-mib", type=float, default=1)
ap.add_argument("--max-mib", type=float, default=256)
ap.add_argument("--empty-cache-every", type=int, default=50, help="0 = never release cached segments")
ap.add_argument("--sleep", type=float, default=0.01, help="seconds per step")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tenant", default="churn")
ap.add_argument("--mem-frac", type=float, default=None)
args = ap.parse_args()

tenant = Tenant(args.tenant, args.mem_frac)
rng = random.Random(args.seed)
live, used = [], 0
lo, hi = math.log(args.min_mib), math.log(args.max_mib)
ooms = 0
t0 = time.time()

for step in range(args.steps):
    if args.seconds and time.time() - t0 >= args.seconds:
        break
    mib = math.exp(rng.uniform(lo, hi))
    if live and (used + mib > args.budget_mib or rng.random() < 0.45):
        t = live.pop(rng.randrange(len(live)))
        used -= t.numel() / 2**20
        del t
    else:
        try:
            t = torch.empty(int(mib * 2**20), dtype=torch.uint8, device="cuda")
            t.fill_(step & 0xFF)               # touch it so it is really backed
            live.append(t)
            used += mib
        except torch.OutOfMemoryError:
            ooms += 1
    if args.empty_cache_every and step % args.empty_cache_every == 0:
        torch.cuda.empty_cache()
    if step % 100 == 0:
        print(f"[{args.tenant}] step {step} live={len(live)} used={used:.0f} MiB "
              f"reserved={torch.cuda.memory_reserved() / 2**20:.0f} MiB ooms={ooms}", flush=True)
    tenant.checkpoint()
    time.sleep(args.sleep)

tenant.done()
