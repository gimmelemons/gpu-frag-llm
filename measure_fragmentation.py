import sys, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MB = 2**20
UNITS = {"KB": 2**10, "MB": 2**20, "GB": 2**30}

def parse_size(s):
    m = re.fullmatch(r"(\d+)\s*(KB|MB|GB)", s.strip().upper())
    return int(m.group(1)) * UNITS[m.group(2)]

def load(path):
    df = pd.read_csv(path, dtype=str)
    for c in ("is_vram", "pa_in_vram_range", "pa_aligned"):
        df[c] = df[c].astype(int)
    df = df[(df.is_vram == 1) & (df.pa_in_vram_range == 1)].copy()
    df["pa_i"] = df.pa.map(lambda x: int(x, 16))
    df["size"] = df.page_size.map(parse_size)
    df["pte"] = df.raw_pte.map(lambda x: int(x, 16))


    # sanity check: decoded PA must match the pa column
    mask48 = (1 << 48) - 1
    dec = df.pte.map(lambda p: ((p >> 8) << 12) & mask48)
    bad = (dec != df.pa_i).sum()
    if bad:
        print(f"WARNING: {bad} rows where PTE-decoded PA != pa column")

    # shared mappings (many VAs -> same PA) must be counted once
    n0 = len(df)
    df = df.drop_duplicates(["pa_i", "size"])
    print(f"{n0} VRAM PTEs -> {len(df)} unique physical pages "
          f"({n0 - len(df)} aliased)")
    return df

def load_reserved(path):
    df = pd.read_csv(path)
    return [(int(s, 16), int(e, 16)) for s, e in zip(df.start, df.end)]

def used_intervals(df, reserved=()):
    iv = list(zip(df.pa_i, df.pa_i + df["size"])) + list(reserved)
    iv.sort()
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged

def free_gaps(merged, vram_base, vram_end):
    gaps, cur = [], vram_base
    for s, e in merged:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < vram_end:
        gaps.append((cur, vram_end))
    return gaps

def aligned_blocks(gaps, block):
    n = 0
    for s, e in gaps:
        a = -(-s // block) * block          # round start up
        b = e // block * block              # round end down
        if b > a:
            n += (b - a) // block
    return n

def report(gaps, targets=(64 * 2**10, 2 * MB, 32 * MB)):
    lens = np.array([e - s for s, e in gaps], dtype=np.int64)
    free = lens.sum()
    out = {"free_MB": free / MB,
           "n_free_runs": len(lens),
           "largest_free_MB": lens.max() / MB,
           "ext_frag_1_minus_largest_over_free": 1 - lens.max() / free}
    for t in targets:
        name = f"{t // 2**10}KB" if t < MB else f"{t // MB}MB"
        out[f"unusable_{name}"] = 1 - lens[lens >= t].sum() / free
        out[f"aligned_{name}_blocks"] = aligned_blocks(gaps, t)
        out[f"aligned_{name}_free_frac"] = aligned_blocks(gaps, t) * t / free
    return out, lens

def plot(merged, gaps, vram_base, vram_end, lens):
    n = (vram_end - vram_base) // (2 * MB)
    occ = np.zeros(n)
    for s, e in merged:
        s = max(s, vram_base); e = min(e, vram_end)
        if e <= s: continue
        i0, i1 = (s - vram_base) // (2 * MB), (e - 1 - vram_base) // (2 * MB)
        for i in range(i0, i1 + 1):
            lo = vram_base + i * 2 * MB
            occ[i] += max(0, min(e, lo + 2 * MB) - max(s, lo))
    occ /= 2 * MB

    W = 128
    pad = (-n) % W
    grid = np.pad(occ, (0, pad), constant_values=np.nan).reshape(-1, W)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    im = ax[0].imshow(grid, vmin=0, vmax=1, aspect="auto")
    ax[0].set_title("VRAM map (cell = 2 MB, color = fraction used)")
    fig.colorbar(im, ax=ax[0])
    ax[1].hist(occ, bins=50); ax[1].set_yscale("log")
    ax[1].set_title("Occupancy per 2 MB region"); ax[1].set_xlabel("fraction used")
    s = np.sort(lens); cdf = np.cumsum(s) / s.sum()
    ax[2].semilogx(s / 2**10, cdf); ax[2].axvline(2048, ls="--", c="r", label="2 MB")
    ax[2].set_xlabel("free run size (KB)")
    ax[2].set_ylabel("fraction of free memory in runs <= size")
    ax[2].legend(); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    path = sys.argv[1]                       # va_pa_sorted_NN.csv
    VRAM_BASE = 0
    VRAM_END = 6 * 2**30                     # GTX 1660 Super
    RESERVED = load_reserved(sys.argv[2]) if len(sys.argv) > 2 else []   # pt_nodes_NN.csv

    df = load(path)
    merged = used_intervals(df, RESERVED)
    gaps = free_gaps(merged, VRAM_BASE, VRAM_END)
    res, lens = report(gaps)
    for k, v in res.items():
        print(f"{k:40s} {v:,.4f}" if isinstance(v, float) else f"{k:40s} {v:,}")
    plot(merged, gaps, VRAM_BASE, VRAM_END, lens)
