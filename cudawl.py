#!/usr/bin/env python3
"""A plain CUDA allocation workload (cudaMalloc / cudaFree through ctypes, no PyTorch).

Profiles:
  model   allocate --eager-mib up front in 4-128 MiB pieces and hold it for the
          whole life (like weights), plus short-lived 2-64 MiB allocations
          (like activations) under --budget-mib
  churn   only random-lifetime allocations of --min-mib..--max-mib under
          --budget-mib
  phased  repeatedly allocate a batch of buffers up to --budget-mib, hold it
          for a few seconds, free it all (like batches or iterations)

It obeys multi_tenant.py's pause protocol (frag_hook.Tenant), reporting its
live allocations, so fleet.py can dump VRAM while it is quiescent.

  python3 cudawl.py --tenant w000 --profile model --life 600 --eager-mib 400
"""
import argparse
import ctypes
import math
import random
import signal
import sys
import time

from frag_hook import Tenant

ap = argparse.ArgumentParser()
ap.add_argument("--tenant", required=True)
ap.add_argument("--profile", choices=["model", "churn", "phased"], default="churn")
ap.add_argument("--life", type=float, default=600, help="seconds to run")
ap.add_argument("--eager-mib", type=float, default=0)
ap.add_argument("--budget-mib", type=float, default=200)
ap.add_argument("--min-mib", type=float, default=1)
ap.add_argument("--max-mib", type=float, default=64)
ap.add_argument("--op-sleep", type=float, default=0.05, help="seconds between allocator calls")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rt = ctypes.CDLL("libcudart.so")
rng = random.Random(args.seed)
MIB = 2**20
live = {}            # ptr -> bytes
ooms = 0
stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)


def alloc(mib):
    global ooms
    p = ctypes.c_void_p()
    if rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(int(mib * MIB))) != 0:
        ooms += 1
        rt.cudaGetLastError()
        return None
    live[p.value] = int(mib * MIB)
    return p.value


def free(ptr):
    rt.cudaFree(ctypes.c_void_p(ptr))
    del live[ptr]


def used_mib(ptrs):
    return sum(live[p] for p in ptrs) / MIB


def logsize(lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


tenant = Tenant(args.tenant,
                segments=lambda: [[p, s] for p, s in live.items()],
                stats=lambda: {"allocated_MB": sum(live.values()) / MIB,
                               "reserved_MB": sum(live.values()) / MIB,
                               "segments": len(live), "ooms": ooms},
                sync=lambda: rt.cudaDeviceSynchronize())

rt.cudaFree(None)                       # create the context
t0 = time.time()
eager = []
if args.profile == "model":
    while used_mib(eager) < args.eager_mib and not stop:
        p = alloc(min(logsize(4, 128), args.eager_mib - used_mib(eager) + 1))
        if p is None:
            break
        eager.append(p)
        tenant.checkpoint()

short = []                              # allocations that come and go
phase_end = 0.0
while not stop and time.time() - t0 < args.life:
    tenant.checkpoint()
    if args.profile == "phased":
        now = time.time()
        if short and now >= phase_end:
            for p in short:
                free(p)
            short = []
        if not short:
            target = args.budget_mib * rng.uniform(0.5, 1.0)
            while used_mib(short) < target:
                p = alloc(logsize(args.min_mib, args.max_mib))
                if p is None:
                    break
                short.append(p)
            phase_end = time.time() + rng.uniform(3, 30)
    else:
        lo, hi = (2, 64) if args.profile == "model" else (args.min_mib, args.max_mib)
        mib = logsize(lo, hi)
        if short and (used_mib(short) + mib > args.budget_mib or rng.random() < 0.45):
            free(short.pop(rng.randrange(len(short))))
        else:
            p = alloc(mib)
            if p is not None:
                short.append(p)
    time.sleep(args.op_sleep)

for p in list(live):
    free(p)
tenant.done()
print(f"[{args.tenant}] {args.profile} ran {time.time() - t0:.0f}s, ooms={ooms}", flush=True)
