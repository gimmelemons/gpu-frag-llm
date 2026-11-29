#!/usr/bin/env python3
"""Run several GPU tenants (separate processes) and watch how their physical VRAM interleaves.

Each tenant is a separate process with its own CUDA context, so it gets its own
GMMU address space (its own PD3 root in the dump). Periodically the controller
pauses all tenants at a step boundary (frag_hook.Tenant), takes one VRAM dump,
attributes each PD3 root to the tenant whose PyTorch segment VAs it maps, and
records per-tenant and global fragmentation.

  python multi_tenant.py \\
      --tenant infer:"qwen.py --model Qwen/Qwen2.5-1.5B-Instruct --requests 300 --max-batch 2 --max-prompt 1024" \\
      --tenant churn:"churn.py --budget-mib 1024 --steps 100000" \\
      --stagger 60 --interval 30 --outdir mt_out/infer_churn

  python multi_tenant.py --from-dir mt_out/infer_churn     # re-analyze saved snapshots, no GPU

Tenant spec is NAME:"SCRIPT ARGS..."; --tenant NAME is appended automatically.
"""
import argparse
import bisect
import csv
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dump_extract_pt as dpt
import frag_monitor as fm
import measure_fragmentation as mf

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 2**20
SLOT = 2 * MB

# Categorical slots in fixed order (dataviz reference palette); reserved grays for non-tenants.
TENANT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
OTHER_COLOR, PT_COLOR, FREE_COLOR = "#8c8b85", "#0b0b0b", "#f0efec"

# Contiguous-region size buckets (MiB, [lo, hi)): count and total MiB per bucket.
BUCKETS = [(0, 2, "lt2MB"), (2, 32, "2to32MB"), (32, 256, "32to256MB"), (256, float("inf"), "ge256MB")]
BUCKET_FIELDS = [f"{p}_{b}" for _, _, b in BUCKETS for p in ("n", "MB")]
TENANT_FIELDS = (["timestamp", "tenant", "synced", "roots", "used_MB", "torch_reserved_MB",
                  "n_runs", "largest_run_MB", "median_run_MB", "mean_run_MB", "smallest_run_MB"]
                 + BUCKET_FIELDS
                 + ["n_vapa_runs", "largest_vapa_run_MB", "median_vapa_run_MB"]
                 + [f"vapa_{f}" for f in BUCKET_FIELDS] + ["foreign_neighbor_frac"])
# kind "pa": physically adjacent pages of one owner (VA order ignored).
# kind "vapa": additionally adjacent in that owner's VA space, i.e. one block a
#              TLB could in principle cover with a single larger entry.
REGION_FIELDS = ["owner", "kind", "start", "end", "va_start", "size_MB"]
GLOBAL_EXTRA = ["owners", "owner_switches", "unsynced"]


# ---------------------------------------------------------------- parsing / attribution

def parse_rooted(text):
    """Leaf pages tagged with the PD3 root they were found under, plus node->root map."""
    pages, nodes, root = [], {}, None
    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith("PD3@"):
            root = int(s[4:].split()[0], 16)
        for _, addr in dpt.NODE_RE.findall(line):
            nodes.setdefault(int(addr, 16), root)          # first root that prints it
        m = dpt.PAGE_RE.search(line)
        if m:
            num, unit, pa, va, ap, _ = m.groups()
            pages.append({"va": int(va, 16), "pa": int(pa, 16), "root": root,
                          "size": int(num) * (1024 if unit == "KB" else MB), "ap": ap or "??"})
    return pages, nodes


def attribute_roots(pages, reports):
    """root -> tenant name, by which tenant's PyTorch segments cover the most mapped bytes."""
    iv = sorted((s, s + n, name) for name, r in reports.items() for s, n in r.get("segments") or [])
    starts = [s for s, _, _ in iv]
    votes = defaultdict(lambda: defaultdict(int))
    for p in pages:
        i = bisect.bisect_right(starts, p["va"]) - 1
        if i >= 0 and p["va"] < iv[i][1]:
            votes[p["root"]][iv[i][2]] += p["size"]
    return {root: max(v, key=v.get) for root, v in votes.items()}


def runs(intervals):
    """Merge [start, end) intervals that touch; return the merged list."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def slot_owners(owned, vram_end):
    """Owner label of every 2 MiB physical slot (owner with most bytes in it), '' if free."""
    n = vram_end // SLOT
    best = [("", 0)] * n
    acc = defaultdict(int)
    for owner, ivs in owned.items():
        for s, e in ivs:
            a = s
            while a < e:
                k = a // SLOT
                b = min(e, (k + 1) * SLOT)
                acc[(k, owner)] += b - a
                a = b
    for (k, owner), nbytes in acc.items():
        if k < n and nbytes > best[k][1]:
            best[k] = (owner, nbytes)
    return [o for o, _ in best]


def region_stats(ivs):
    """Number and sizes of contiguous regions: summary stats plus per-bucket counts and MiB."""
    lens = np.array([e - s for s, e in ivs], dtype=np.float64) / MB
    out = {"n_runs": len(lens),
           "largest_run_MB": lens.max() if len(lens) else 0.0,
           "median_run_MB": float(np.median(lens)) if len(lens) else 0.0,
           "mean_run_MB": lens.mean() if len(lens) else 0.0,
           "smallest_run_MB": lens.min() if len(lens) else 0.0}
    for lo, hi, b in BUCKETS:
        sel = lens[(lens >= lo) & (lens < hi)]
        out[f"n_{b}"], out[f"MB_{b}"] = len(sel), sel.sum()
    return out


def vapa_runs(pages):
    """Merge pages that are adjacent in VA *and* PA. Returns [(pa_start, pa_end, va_start)]."""
    out = []
    for p in sorted(pages, key=lambda p: p["va"]):
        if out and p["va"] == out[-1][3] and p["pa"] == out[-1][1]:
            out[-1][1] += p["size"]
            out[-1][3] += p["size"]
        else:
            out.append([p["pa"], p["pa"] + p["size"], p["va"], p["va"] + p["size"]])
    return [(a, b, v) for a, b, v, _ in out]


def vapa_stats(rs):
    st = region_stats([(a, b) for a, b, _ in rs])
    out = {"n_vapa_runs": st["n_runs"], "largest_vapa_run_MB": st["largest_run_MB"],
           "median_vapa_run_MB": st["median_run_MB"]}
    out.update({f"vapa_{f}": st[f] for f in BUCKET_FIELDS})
    return out


def analyze(text, reports, vram_end):
    pages, nodes = parse_rooted(text)
    kept, _, _ = fm.filter_pages(pages, vram_end)
    root_owner = attribute_roots(kept, reports)

    owned = defaultdict(list)
    roots_of = defaultdict(set)
    pages_of = defaultdict(list)
    for p in kept:
        o = root_owner.get(p["root"], "other")
        owned[o].append((p["pa"], p["pa"] + p["size"]))
        roots_of[o].add(p["root"])
        pages_of[o].append(p)
    for pa, _ in nodes.items():
        if pa < vram_end:
            owned["pagetables"].append((pa, pa + dpt.PT_NODE_BYTES))
    owned = {o: runs(iv) for o, iv in owned.items()}

    # Global: the existing single-tenant metrics, plus how often ownership changes along PA.
    g = fm.analyze(text, vram_end)
    seq = sorted((s, e, o) for o, ivs in owned.items() if o != "pagetables" for s, e in ivs)
    g["owner_switches"] = sum(1 for a, b in zip(seq, seq[1:]) if a[2] != b[2])
    g["owners"] = len([o for o in owned if o in reports])

    # Free regions: gaps between everything that is mapped or holds a page-table node.
    every = runs([iv for ivs in owned.values() for iv in ivs])
    free = [list(gp) for gp in mf.free_gaps(every, 0, vram_end)]
    vapa = {o: vapa_runs(ps) for o, ps in pages_of.items()}
    regions = [{"owner": o, "kind": "pa", "start": hex(s0), "end": hex(e0), "va_start": "",
                "size_MB": (e0 - s0) / MB}
               for o, ivs in list(owned.items()) + [("free", free)] for s0, e0 in ivs]
    regions += [{"owner": o, "kind": "vapa", "start": hex(s0), "end": hex(e0), "va_start": hex(v),
                 "size_MB": (e0 - s0) / MB}
                for o, rs in vapa.items() for s0, e0, v in rs]
    regions.sort(key=lambda r: (r["kind"], int(r["start"], 16)))

    slots = slot_owners(owned, vram_end)
    rows = []
    for name in sorted(set(reports) | {o for o in owned if o not in ("pagetables",)}):
        ivs = owned.get(name, [])
        lens = np.array([e - s for s, e in ivs], dtype=np.int64)
        mine = [k for k, o in enumerate(slots) if o == name]
        neigh = [slots[j] for k in mine for j in (k - 1, k + 1)
                 if 0 <= j < len(slots) and slots[j] not in ("", "pagetables")]
        r = reports.get(name, {})
        rows.append({
            "tenant": name,
            "synced": int(r.get("synced", False)),
            "roots": " ".join(hex(x) for x in sorted(roots_of.get(name, [])) if x is not None),
            "used_MB": lens.sum() / MB if len(lens) else 0.0,
            "torch_reserved_MB": (r.get("stats") or {}).get("reserved_MB", ""),
            **region_stats(ivs),
            **vapa_stats(vapa.get(name, [])),
            "foreign_neighbor_frac": (sum(o != name for o in neigh) / len(neigh)) if neigh else 0.0,
        })
    rows.append({"tenant": "free", "used_MB": 0.0, **region_stats(free)})
    return g, rows, slots, regions


# ---------------------------------------------------------------- plots

def color_map(names):
    tenants = [n for n in names if n not in ("other", "pagetables", "")]
    cmap = {n: TENANT_COLORS[i % len(TENANT_COLORS)] for i, n in enumerate(tenants)}
    cmap.update({"other": OTHER_COLOR, "pagetables": PT_COLOR, "": FREE_COLOR})
    return cmap


def plot_map(slots, tenant_order, title, png):
    """VRAM as a grid of 2 MiB slots; each row is 128 MiB of physical address space."""
    cols = 64
    cmap = color_map(tenant_order)
    order = list(cmap)
    idx = np.array([order.index(o) if o in cmap else order.index("other") for o in slots])
    grid = idx.reshape(-1, cols)
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(11, 0.18 * grid.shape[0] + 1.6))
    ax.imshow(grid, cmap=ListedColormap([cmap[o] for o in order]), vmin=0, vmax=len(order) - 1,
              aspect="auto", interpolation="nearest")
    ax.set_yticks(range(0, grid.shape[0], 8))
    ax.set_yticklabels([f"{r * cols * 2 / 1024:.0f} GiB" for r in range(0, grid.shape[0], 8)])
    ax.set_xticks([])
    ax.set_xlabel("physical address → (each row = 128 MiB, each cell = 2 MiB)")
    ax.set_title(title, loc="left", fontsize=10)
    present = [o for o in order if o in set(slots)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[o]) for o in present]
    ax.legend(handles, [o or "free" for o in present], loc="upper left",
              bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def plot_regions(regions, tenant_order, title, png):
    """Each program's contiguous regions as dots on a log size axis; physical-only vs VA+PA."""
    df = pd.DataFrame(regions)
    cmap = color_map(tenant_order)
    progs = [o for o in tenant_order if o in set(df["owner"])]
    if not progs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.8 * len(progs) + 1.8), sharex=True, sharey=True)
    for ax, kind, sub in ((axes[0], "pa", "Physically contiguous"),
                          (axes[1], "vapa", "Contiguous in both VA and PA")):
        for y, o in enumerate(progs):
            sz = df.loc[(df["owner"] == o) & (df["kind"] == kind), "size_MB"].to_numpy()
            if not len(sz):
                continue
            jitter = (np.random.default_rng(y).random(len(sz)) - 0.5) * 0.35
            ax.scatter(sz, y + jitter, s=64, color=cmap[o], edgecolor="white", linewidth=1, zorder=3)
            ax.annotate(f"n={len(sz)}  largest={sz.max():.4g} MiB", (0, y - 0.38),
                        xycoords=("axes fraction", "data"), fontsize=9, color="#52514e")
        ax.set_xscale("log")
        for b in (2, 32, 256):                          # bucket edges used in tenants.csv
            ax.axvline(b, color="#c3c2b7", linewidth=1, zorder=1)
        ax.set_title(sub, loc="left", fontsize=10)
        ax.set_xlabel("region size (MiB, log; lines at 2 / 32 / 256)")
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(progs)))
    axes[0].set_yticklabels(progs)
    axes[0].set_ylim(len(progs) - 0.5, -0.6)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    plt.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def plot_timeline(outdir, tenant_order=None):
    tp = os.path.join(outdir, "tenants.csv")
    if not os.path.exists(tp):
        return
    td = pd.read_csv(tp)
    if td.empty:
        return
    td["t"] = pd.to_datetime(td["timestamp"], format="%Y%m%d_%H%M%S")
    names = tenant_order or [n for n in dict.fromkeys(td["tenant"]) if n not in ("free", "other", "pagetables")]
    td = td[td["tenant"].isin(names)]
    if td.empty:
        return
    cmap = color_map(names)

    fig, ax = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    panels = [("n_runs", "Physically contiguous regions (count)"),
              ("largest_run_MB", "Largest physically contiguous region (MiB)"),
              ("n_vapa_runs", "VA+PA contiguous regions (count)"),
              ("largest_vapa_run_MB", "Largest VA+PA contiguous region (MiB)"),
              ("median_run_MB", "Median physically contiguous region (MiB)"),
              ("used_MB", "Total mapped (MiB)")]
    for a, (col, title) in zip(ax.flat, panels):
        for n in names:
            d = td[td["tenant"] == n]
            a.plot(d["t"], d[col], marker="o", markersize=4, linewidth=2, label=n, color=cmap[n])
        a.set_ylim(0, max(1, td[col].max() * 1.15))
        a.set_title(title, loc="left")
        a.grid(alpha=0.25)
        a.tick_params(axis="x", rotation=30)
    ax[0][0].legend(frameon=False)
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "multi_tenant_timeline.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- controller

def append(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_reports(mt_dir):
    out = {}
    for p in glob.glob(os.path.join(mt_dir, "*.json")):
        try:
            with open(p) as f:
                r = json.load(f)
            out[r["name"]] = r
        except (OSError, ValueError, KeyError):
            pass
    return out


def record(outdir, ts, text, reports, vram_end, tenant_order):
    g, rows, slots, regions = analyze(text, reports, vram_end)
    g["unsynced"] = " ".join(n for n, r in reports.items() if r.get("state") != "done" and not r.get("synced"))
    append(os.path.join(outdir, "metrics.csv"), fm.FIELDS + GLOBAL_EXTRA, {"timestamp": ts, **g})
    for r in rows:
        append(os.path.join(outdir, "tenants.csv"), TENANT_FIELDS, {"timestamp": ts, **r})
    with open(os.path.join(outdir, f"regions_{ts}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGION_FIELDS)
        w.writeheader()
        w.writerows(regions)
    plot_regions(regions, tenant_order, f"{ts}   contiguous regions by owner",
                 os.path.join(outdir, f"regions_{ts}.png"))
    plot_map(slots, tenant_order, f"{ts}   switches={g['owner_switches']}  ext_frag={g['ext_frag']:.3f}",
             os.path.join(outdir, f"vram_map_{ts}.png"))
    plot_timeline(outdir, tenant_order)
    summary = "  ".join(f"{r['tenant']}: {r['n_runs']} PA regions (largest {r['largest_run_MB']:.0f} MiB), "
                        f"{r['n_vapa_runs']} VA+PA (largest {r['largest_vapa_run_MB']:.0f} MiB)"
                        for r in rows if r["tenant"] in tenant_order)
    print(f"[{ts}] switches={g['owner_switches']} ext_frag={g['ext_frag']:.3f} "
          f"largest_free={g['largest_free_MB']:.0f}MiB | {summary}"
          + (f" | unsynced: {g['unsynced']}" if g["unsynced"] else ""), flush=True)


def snapshot(mt_dir, outdir, epoch, procs, timeout, vram_end, tenant_order):
    pause = os.path.join(mt_dir, "pause")
    with open(pause + ".tmp", "w") as f:
        f.write(str(epoch))
    os.replace(pause + ".tmp", pause)
    t0 = time.time()
    try:
        while True:
            reports = read_reports(mt_dir)
            waiting = [n for n, p in procs.items() if p.poll() is None
                       and reports.get(n, {}).get("state") != "done"
                       and reports.get(n, {}).get("epoch") != str(epoch)]
            if not waiting or time.time() - t0 > timeout:
                break
            time.sleep(0.1)
        for n, r in reports.items():
            r["synced"] = r.get("epoch") == str(epoch)
            if not r["synced"]:
                r["segments"] = r.get("segments") or []    # attribution may miss this tenant
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        text = fm.dump_and_extract()
    finally:
        os.remove(pause)                                 # always resume tenants
    with open(os.path.join(outdir, f"extracted_pagetables_{ts}.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(outdir, f"tenants_{ts}.json"), "w") as f:
        json.dump(reports, f)
    record(outdir, ts, text, reports, vram_end, tenant_order)


def reanalyze(outdir, vram_end):
    for name in ("metrics.csv", "tenants.csv"):
        if os.path.exists(os.path.join(outdir, name)):
            os.remove(os.path.join(outdir, name))
    for tj in sorted(glob.glob(os.path.join(outdir, "tenants_*.json"))):
        ts = os.path.basename(tj)[len("tenants_"):-len(".json")]
        with open(tj) as f:
            reports = json.load(f)
        with open(os.path.join(outdir, f"extracted_pagetables_{ts}.txt")) as f:
            text = f.read()
        record(outdir, ts, text, reports, vram_end, sorted(reports))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tenant", action="append", default=[], help='NAME:"script.py args" (repeatable)')
    ap.add_argument("--stagger", type=float, default=30, help="seconds between tenant launches")
    ap.add_argument("--interval", type=float, default=30, help="seconds between snapshots")
    ap.add_argument("--pause-timeout", type=float, default=120,
                    help="max seconds to wait for tenants to reach a checkpoint (e.g. while loading)")
    ap.add_argument("--duration", type=float, default=0,
                    help="stop after this many seconds: take a final snapshot, then stop all tenants (0 = no limit)")
    ap.add_argument("--outdir", default="mt_out/run")
    ap.add_argument("--vram-gib", type=float, default=dpt.VRAM_SIZE / 2**30)
    ap.add_argument("--from-dir", help="re-analyze a finished run's saved snapshots (no GPU)")
    args = ap.parse_args()
    vram_end = int(args.vram_gib * 2**30)

    if args.from_dir:
        reanalyze(args.from_dir, vram_end)
        return
    if not args.tenant:
        ap.error("give at least one --tenant")

    outdir = os.path.abspath(args.outdir)
    mt_dir = os.path.join(outdir, "rendezvous")
    os.makedirs(mt_dir, exist_ok=True)
    for p in glob.glob(os.path.join(mt_dir, "*")):
        os.remove(p)

    specs = []
    for spec in args.tenant:
        name, _, cmd = spec.partition(":")
        specs.append((name, shlex.split(cmd)))
    tenant_order = [n for n, _ in specs]
    with open(os.path.join(outdir, "run.json"), "w") as f:
        json.dump({"argv": sys.argv, "tenants": specs, "started": datetime.now().isoformat()}, f, indent=1)

    env = dict(os.environ, MT_DIR=mt_dir)
    procs, logs, epoch = {}, [], 0
    pending = list(specs)
    next_launch = time.time()
    t_start = time.time()
    next_snap = t_start + args.interval
    try:
        while pending or any(p.poll() is None for p in procs.values()):
            now = time.time()
            if args.duration and now - t_start >= args.duration:
                print(f"--duration {args.duration:.0f}s reached: final snapshot, then stopping tenants", flush=True)
                epoch += 1
                try:
                    snapshot(mt_dir, outdir, epoch, procs, args.pause_timeout, vram_end, tenant_order)
                except Exception as e:
                    print(f"final snapshot skipped: {e}", file=sys.stderr, flush=True)
                break
            if pending and now >= next_launch:
                name, cmd = pending.pop(0)
                log = open(os.path.join(outdir, f"{name}.log"), "w")
                logs.append(log)
                procs[name] = subprocess.Popen([sys.executable, *cmd, "--tenant", name], cwd=HERE,
                                               env=env, stdout=log, stderr=subprocess.STDOUT)
                print(f"launched {name} (pid {procs[name].pid}): {' '.join(cmd)}", flush=True)
                next_launch = now + args.stagger
            if now >= next_snap:
                epoch += 1
                try:
                    snapshot(mt_dir, outdir, epoch, procs, args.pause_timeout, vram_end, tenant_order)
                except Exception as e:                    # keep the run alive
                    print(f"snapshot {epoch} skipped: {e}", file=sys.stderr, flush=True)
                next_snap = time.time() + args.interval
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nstopping tenants")
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()                           # SIGTERM; frees its GPU memory on exit
        deadline = time.time() + 15
        for p in procs.values():
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()                                # stuck (e.g. inside a CUDA call)
        for log in logs:
            log.close()
    for n, p in procs.items():
        code = p.wait()
        print(f"{n}: " + ("stopped" if code in (-15, -9) else f"exit {code}"))
    print(f"results in {outdir}")


if __name__ == "__main__":
    main()
