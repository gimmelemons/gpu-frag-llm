#!/usr/bin/env python3
"""Dump VRAM -> extract GMMU page tables -> measure external fragmentation.

  python3 frag_monitor.py                      # one snapshot
  python3 frag_monitor.py --interval 5         # snapshot every 5 s until Ctrl+C
  python3 frag_monitor.py --interval 5 --count 100
  python3 frag_monitor.py --from-file extracted_pagetables_01.txt   # no dump
  python3 frag_monitor.py --plot-only          # redraw plot from metrics.csv
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")                      # write PNGs, never block on a window
import matplotlib.pyplot as plt
import pandas as pd

import dump_extract_pt as dpt              # PAGE_RE, extract_nodes, tool paths, filters
import measure_fragmentation as mf         # used_intervals, free_gaps, report

MB = 2**20
FIELDS = ["timestamp", "mappings", "rejected", "non_vram", "pt_nodes", "used_MB",
          "free_MB", "n_free_runs", "largest_free_MB", "ext_frag",
          "unusable_2MB", "aligned_2MB_blocks", "aligned_2MB_free_frac",
          "unusable_32MB", "aligned_32MB_free_frac"]


def parse_pages(text):
    pages = []
    for line in text.splitlines():
        m = dpt.PAGE_RE.search(line)
        if not m:
            continue
        num, unit, pa, va, ap, raw = m.groups()
        pages.append({"va": int(va, 16), "pa": int(pa, 16),
                      "size": int(num) * (1024 if unit == "KB" else MB),
                      "ap": ap or "??"})
    return pages


def filter_pages(pages, vram_end):
    kept, seen = [], set()
    rejected = non_vram = 0
    for p in pages:
        if p["ap"] != "VL":                       # sysmem / peer: not this GPU's VRAM
            non_vram += 1
        elif p["pa"] % p["size"]:                 # walker artifact
            rejected += 1
        elif dpt.EXCLUDE_PA_ZERO and p["pa"] == 0:
            rejected += 1
        elif p["pa"] + p["size"] > vram_end:
            rejected += 1
        else:
            key = (p["va"], p["pa"], p["size"])
            if key not in seen:
                seen.add(key)
                kept.append(p)
    return kept, rejected, non_vram


def analyze(text, vram_end):
    pages, rejected, non_vram = filter_pages(parse_pages(text), vram_end)
    if not pages:
        raise ValueError("no valid VRAM pages parsed (bad or inconsistent dump?)")
    nodes = [pa for pa in dpt.extract_nodes(text) if pa < vram_end]

    df = pd.DataFrame({"pa_i": [p["pa"] for p in pages],
                       "size": [p["size"] for p in pages]})
    reserved = [(pa, pa + dpt.PT_NODE_BYTES) for pa in nodes]
    merged = mf.used_intervals(df, reserved)
    gaps = mf.free_gaps(merged, 0, vram_end)
    if not gaps:
        raise ValueError("no free gaps: VRAM looks completely used")
    res, _ = mf.report(gaps)
    return {
        "mappings": len(pages), "rejected": rejected, "non_vram": non_vram,
        "pt_nodes": len(nodes),
        "used_MB": vram_end / MB - res["free_MB"],
        "free_MB": res["free_MB"],
        "n_free_runs": res["n_free_runs"],
        "largest_free_MB": res["largest_free_MB"],
        "ext_frag": res["ext_frag_1_minus_largest_over_free"],
        "unusable_2MB": res["unusable_2MB"],
        "aligned_2MB_blocks": res["aligned_2MB_blocks"],
        "aligned_2MB_free_frac": res["aligned_2MB_free_frac"],
        "unusable_32MB": res["unusable_32MB"],
        "aligned_32MB_free_frac": res["aligned_32MB_free_frac"],
    }


def dump_and_extract():
    d = subprocess.run(dpt.DUMPER_CMD, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True)
    if d.returncode != 0:
        raise RuntimeError(f"dumper failed ({d.returncode}): {d.stderr.strip()[:300]}")
    e = subprocess.run(dpt.EXTRACTOR_CMD, capture_output=True, text=True)
    if e.returncode != 0 or not e.stdout.strip():
        raise RuntimeError(f"extractor failed ({e.returncode}): {e.stderr.strip()[:300]}")
    return e.stdout


def append_metrics(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def plot_timeline(metrics_path, png_path, vram_gib=dpt.VRAM_SIZE / 2**30):
    if not os.path.exists(metrics_path):
        return
    df = pd.read_csv(metrics_path)
    if df.empty:
        return
    t = pd.to_datetime(df["timestamp"], format="%Y%m%d_%H%M%S")
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    # Fixed, zero-based y axes so small changes are not magnified.
    ax[0][0].plot(t, df["n_free_runs"], marker="o")
    ax[0][0].set_ylim(0, max(1, df["n_free_runs"].max() * 1.2))
    ax[0][0].set_title("Number of free runs (more = more broken up)")

    ax[0][1].plot(t, df["used_MB"] / 1024, marker="o", label="used")
    ax[0][1].plot(t, df["largest_free_MB"] / 1024, marker="o", label="largest free run")
    ax[0][1].set_ylim(0, vram_gib)
    ax[0][1].set_yticks(range(0, int(vram_gib) + 1))
    ax[0][1].set_ylabel("GiB")
    ax[0][1].set_title("Used memory vs largest free run (GiB)")
    ax[0][1].legend()

    ax[1][0].plot(t, df["aligned_2MB_free_frac"], marker="o", label="aligned 2MB frac")
    ax[1][0].plot(t, 1 - df["unusable_2MB"], marker="o", label="1 - unusable_2MB")
    ax[1][0].set_ylim(0, 1.02)
    ax[1][0].set_title("Free memory usable for 2 MB pages")
    ax[1][0].legend()

    ax[1][1].plot(t, df["ext_frag"], marker="o")
    ax[1][1].set_ylim(0, 1)
    ax[1][1].set_title("ext_frag = 1 - largest/free")

    for a in ax.flat:
        a.grid(alpha=0.3)
        a.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=0,
                    help="seconds between snapshots (0 = single snapshot)")
    ap.add_argument("--count", type=int, default=0, help="stop after N snapshots")
    ap.add_argument("--outdir", default="frag_out")
    ap.add_argument("--vram-gib", type=float, default=dpt.VRAM_SIZE / 2**30)
    ap.add_argument("--from-file", help="analyze a saved extractor output; no dump")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    metrics_path = os.path.join(args.outdir, "metrics.csv")
    png_path = os.path.join(args.outdir, "fragmentation_timeline.png")
    vram_end = int(args.vram_gib * 2**30)

    if args.plot_only:
        plot_timeline(metrics_path, png_path, vram_end / 2**30)
        print(f"wrote {png_path}")
        return

    n = 0
    try:
        while True:
            t0 = time.time()
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                if args.from_file:
                    text = open(args.from_file).read()
                else:
                    text = dump_and_extract()
                    with open(os.path.join(args.outdir, f"extracted_pagetables_{ts}.txt"), "w") as f:
                        f.write(text)
                m = analyze(text, vram_end)
                append_metrics(metrics_path, {"timestamp": ts, **m})
                n += 1
                print(f"[{ts}] used={m['used_MB']:.1f} MiB  free={m['free_MB']:.1f}  "
                      f"runs={m['n_free_runs']}  largest={m['largest_free_MB']:.1f}  "
                      f"ext_frag={m['ext_frag']:.4f}  aligned2MB={m['aligned_2MB_free_frac']:.4f}  "
                      f"(rejected={m['rejected']}, non-VRAM={m['non_vram']})")
                plot_timeline(metrics_path, png_path, vram_end / 2**30)
            except Exception as e:                  # keep the monitor alive
                print(f"[{ts}] snapshot skipped: {e}", file=sys.stderr)

            if args.from_file or not args.interval or (args.count and n >= args.count):
                break
            time.sleep(max(0, args.interval - (time.time() - t0)))
    except KeyboardInterrupt:
        print("\nstopped")

    plot_timeline(metrics_path, png_path, vram_end / 2**30)
    print(f"metrics: {metrics_path}\nplot:    {png_path}")


if __name__ == "__main__":
    main()