import subprocess
import re
import os
import sys
import csv
import glob

# --- CONFIGURATION ---
# Everything is derived from this script's own folder so it can be dropped into
# any sample directory (vectorAdd, transpose, ...) without edits. The sample
# binary is assumed to share the folder name (transpose/transpose); override
# CUDA_BINARY_NAME below if a particular sample differs.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUDA_BINARY_NAME = os.path.basename(SCRIPT_DIR)
CUDA_BINARY = os.path.join(SCRIPT_DIR, CUDA_BINARY_NAME)
DUMP_FILE = os.path.join(SCRIPT_DIR, "xyz")  # VRAM dump lives next to the script

# Paths to the external tools (these stay fixed -- they live outside the sample)
DUMPER_BIN = "/home/hari/open-gpu-kernel-modules/dumper/dumper"
EXTRACTOR_BIN = "/home/hari/gpu-tlb/extractor/extractor"

DUMPER_CMD = [DUMPER_BIN, "-d", "0", "-s", "0", "-b", "0xf0000000", "-o", DUMP_FILE]
EXTRACTOR_CMD = [EXTRACTOR_BIN, DUMP_FILE]

# Each pause point (after a cudaMalloc / cudaFree) produces one numbered set of
# files, so you can see the page tables + contiguity evolve step by step.
PAGETABLE_PREFIX = os.path.join(SCRIPT_DIR, "extracted_pagetables")
CSV_PREFIX = os.path.join(SCRIPT_DIR, "va_pa_sorted")
NODES_PREFIX = os.path.join(SCRIPT_DIR, "pt_nodes")


def pagetable_file(step):
    return f"{PAGETABLE_PREFIX}_{step:02d}.txt"


def csv_file(step):
    return f"{CSV_PREFIX}_{step:02d}.csv"


def nodes_file(step):
    return f"{NODES_PREFIX}_{step:02d}.csv"


# Constants
BYTES_PER_2MB_PAGE = 2 * 1024 * 1024  # 2,097,152 bytes
PT_NODE_BYTES = 4096                  # every PDx/PT node is treated as one 4 KB frame

# Substring of the pause prompt the program prints right before it blocks on
# getchar(). This must match the *prompt itself* (not a status line like
# "Test PASSED"), otherwise we'd dump before the program is actually paused.
# The prompt is matched even without a trailing newline.
READY_MARKERS = ["Press Enter"]

# --- PAGE-TABLE PARSING (contiguity is computed straight from these) ---
# Matches lines like:  64KB-Page@0x0002410000   VA: 0x0121010000  |V:1|...
#                      2MB-Page@0x0002430000    VA: 0x24200400000 |V:1|...
PAGE_RE = re.compile(
    r"(\d+)(KB|MB)-Page@(0x[0-9a-fA-F]+)\s+VA:\s*(0x[0-9a-fA-F]+)"
    r"(?:.*?\|AP:([A-Z]{2}))?(?:.*?\|RAW:(0x[0-9a-fA-F]+))?")
# Matches page-table node headers: PD3@0x..., PD2@..., PD1@..., PD0@..., PT@...
NODE_RE = re.compile(r"\b(PD[0-3]|PT)@(0x[0-9a-fA-F]+)")

# Aperture codes printed by the extractor (PTE bits 2:1):
#   VL = video memory (local VRAM), VP = video memory (peer GPU),
#   SC = system memory coherent,    SN = system memory non-coherent
APERTURE_NAMES = {
    "VL": "vram_local",
    "VP": "vram_peer",
    "SC": "sysmem_coherent",
    "SN": "sysmem_noncoherent",
}
# GTX 1660 Super: 6 GiB VRAM -> valid VRAM PAs are 0x0..0x180000000
VRAM_SIZE = 0x180000000

# A mapping to PA 0x0 (seen with RAW 0x0f00000000000001, unlike every other
# entry) is probably a placeholder/special mapping, not real allocated VRAM.
# Set to False to keep it and compare results both ways.
EXCLUDE_PA_ZERO = True


def dump_and_extract(step, label):
    """Dump VRAM, extract the GMMU page tables, save them to a per-step file
    (with a header line recording the checkpoint label), and analyze."""
    print(f"  -> Dumping VRAM while process is paused...")
    subprocess.run(DUMPER_CMD, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"  -> Extracting GMMU page tables...")
    ext_process = subprocess.Popen(EXTRACTOR_CMD, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    extractor_out, _ = ext_process.communicate()

    pt_path = pagetable_file(step)
    with open(pt_path, "w") as f:
        f.write(f"# STEP {step}: {label}\n")
        f.write(extractor_out)
    print(f"  -> Saved page tables to {pt_path}")

    analyze_contiguous_regions(extractor_out, csv_file(step), step, label)


def run_live_pipeline():
    print("[live] Launching CUDA program...")

    process = subprocess.Popen(
        CUDA_BINARY,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    step = 0
    last_op = "initial"  # most recent cudaMalloc/cudaFree line seen
    buf = ""             # current line, which may not be newline-terminated

    # Read char-by-char so we can detect the pause prompt even though it has no
    # trailing newline (the program blocks on getchar() right after printing it,
    # so a readline() would deadlock waiting for a newline that never comes).
    while True:
        ch = process.stdout.read(1)

        if ch == "":  # EOF -- program exited, no more checkpoints
            if buf.strip():
                print(f"[CUDA] {buf.strip()}")
            break

        if ch == "\n":
            line = buf
            buf = ""
            print(f"[CUDA] {line.strip()}")
            # Track the most recent alloc/free line so each checkpoint can be
            # labelled (e.g. "after cudaMalloc d_A").
            low = line.lower()
            if "malloc" in low:
                last_op = line.strip()
            elif "free" in low:
                last_op = line.strip()
            continue

        buf += ch

        # Pause prompt detected (no newline yet): dump + analyze, then resume.
        if any(marker in buf for marker in READY_MARKERS):
            print(f"[CUDA] {buf.strip()}")
            buf = ""
            step += 1
            print(f"\n🚀 Checkpoint #{step} ({last_op}) -- intercepting GMMU state...")
            dump_and_extract(step, last_op)

            try:
                process.stdin.write("\n")
                process.stdin.flush()
            except Exception:
                process.terminate()
                break

    if step == 0:
        print("❌ Program never hit a checkpoint (no READY_MARKERS seen).")
    else:
        print(f"\n✅ Done. Captured {step} checkpoint(s).")


def analyze_from_saved():
    """Re-run only the contiguity analysis on every per-step page-table file
    saved by a prior live run. Lets you iterate on the analysis without
    relaunching the CUDA program or re-dumping VRAM."""
    files = sorted(glob.glob(f"{PAGETABLE_PREFIX}_*.txt"))
    if not files:
        print(f"❌ No {PAGETABLE_PREFIX}_NN.txt files found. "
              f"Run the live pipeline once first.")
        return

    print(f"[offline] Found {len(files)} checkpoint file(s).")
    for path in files:
        with open(path) as f:
            text = f.read()

        # Recover step number + label from the header line we wrote.
        step, label = None, ""
        header = re.match(r"#\s*STEP\s+(\d+):\s*(.*)", text.splitlines()[0]) if text else None
        if header:
            step, label = int(header.group(1)), header.group(2).strip()
        else:
            m = re.search(r"_(\d+)\.txt$", path)
            step = int(m.group(1)) if m else 0

        analyze_contiguous_regions(text, csv_file(step), step, label)


def extract_nodes(extractor_text):
    """Collect every page-table node (PD3/PD2/PD1/PD0/PT) address.

    These nodes live in VRAM but never appear as leaf mappings, so they must be
    counted as used frames or free space is overestimated. Returns
    {pa: set(kinds)} for nodes inside the VRAM range, deduplicated (the same
    node can be printed under several roots)."""
    nodes = {}
    for line in extractor_text.splitlines():
        for kind, addr in NODE_RE.findall(line):
            pa = int(addr, 16)
            if pa < VRAM_SIZE:
                nodes.setdefault(pa, set()).add(kind)
    return nodes


def analyze_contiguous_regions(extractor_text, csv_path, step=None, label=""):
    # Parse every page entry straight out of the extracted page tables. No VA
    # filtering: driver-internal mappings (low VAs) occupy VRAM too and are
    # exactly the small pages that fragment free space.
    title = " GMMU CONTIGUOUS REGION ANALYSIS"
    if step is not None:
        title += f"  --  CHECKPOINT #{step}"
    print("\n" + "="*60)
    print(title)
    if label:
        print(f" Checkpoint: {label}")
    print("="*60)

    raw_pages = []
    for line in extractor_text.splitlines():
        m = PAGE_RE.search(line)
        if not m:
            continue
        num, unit, pa_str, va_str, ap, raw = m.groups()
        size_bytes = int(num) * (1024 if unit == "KB" else 1024 * 1024)
        raw_pages.append({
            'va': int(va_str, 16),
            'pa': int(pa_str, 16),
            'size': size_bytes,
            'size_str': f"{num}{unit}",
            'ap': ap or "??",
            'raw': raw or "",
        })
    if not raw_pages:
        print(f"❌ No page entries found.")
        print("="*60)
        return

    # --- FILTERS -----------------------------------------------------------
    # 1) Drop misaligned pages: a real page's PA is a multiple of its size.
    #    Misaligned "pages" are walker artifacts (a PT node re-read as a PD0).
    # 2) Drop the suspicious PA 0x0 placeholder mapping (optional).
    pages, rejected = [], []
    for p in raw_pages:
        if p['pa'] % p['size'] != 0:
            rejected.append((p, "unaligned PA (walker artifact)"))
        elif EXCLUDE_PA_ZERO and p['pa'] == 0:
            rejected.append((p, "PA 0x0 (suspicious placeholder)"))
        else:
            pages.append(p)

    # Sort by VA and drop exact duplicates (page-table trees can repeat).
    pages.sort(key=lambda x: (x['va'], x['pa'], x['size']))
    seen, deduped = set(), []
    for p in pages:
        key = (p['va'], p['pa'], p['size'])
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    pages = deduped

    if rejected:
        print(f"Rejected {len(rejected)} mapping(s):")
        for p, why in rejected:
            print(f"  VA {hex(p['va']):<16} PA {hex(p['pa']):<12} "
                  f"{p['size_str']:<5} AP:{p['ap']}  -> {why}")
        print()

    if not pages:
        print("❌ No valid pages left after filtering.")
        print("="*60)
        return

    # Dump the VA-sorted mappings as CSV (covers both live and offline).
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["va", "pa", "page_size", "aperture", "is_vram",
                         "pa_in_vram_range", "pa_aligned", "raw_pte"])
        for p in pages:
            writer.writerow([hex(p['va']), hex(p['pa']), p['size_str'],
                             p['ap'], int(p['ap'] in ("VL", "VP")),
                             int(p['pa'] < VRAM_SIZE),
                             int(p['pa'] % p['size'] == 0),
                             p['raw']])
    print(f"{len(pages)} mappings in {csv_path}")

    # Page-table nodes -> reserved 4 KB frames, saved next to the mappings CSV.
    nodes = extract_nodes(extractor_text)
    if step is not None:
        npath = nodes_file(step)
    else:
        npath = os.path.splitext(csv_path)[0] + "_nodes.csv"
    with open(npath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "kinds"])
        for pa in sorted(nodes):
            writer.writerow([hex(pa), hex(pa + PT_NODE_BYTES),
                             "+".join(sorted(nodes[pa]))])
    print(f"{len(nodes)} page-table nodes in {npath}")

    # A run continues while pages are contiguous in BOTH virtual and physical
    # space, stepping by each page's own size.
    contiguous_blocks = []
    current_block = [pages[0]]
    for i in range(1, len(pages)):
        prev, curr = pages[i - 1], pages[i]
        va_adjacent = curr['va'] == prev['va'] + prev['size']
        pa_adjacent = curr['pa'] == prev['pa'] + prev['size']
        same_ap = curr['ap'] == prev['ap']
        same_size = curr['size'] == prev['size']
        if va_adjacent and pa_adjacent and same_ap and same_size:
            current_block.append(curr)
        else:
            contiguous_blocks.append(current_block)
            current_block = [curr]
    contiguous_blocks.append(current_block)

    # Sort blocks by their starting physical address
    contiguous_blocks.sort(key=lambda block: block[0]['pa'])

    # --- REPORT DISCOVERY ---
    # Print the table header
    print("-" * 104)
    print(f"{'Region':<8} | {'Virtual Span':<32} | {'Physical Span':<31} | {'Pages':<6} | {'Page Size':<9} | {'Weight (MB)':<11} | {'AP':<2}")
    print("-" * 104)
    for idx, block in enumerate(contiguous_blocks, 1):
        start, end = block[0], block[-1]
        block_bytes = sum(p['size'] for p in block)

        # Format the ranges as strings
        v_span = f"{hex(start['va'])} -> {hex(end['va'])}"
        p_span = f"{hex(start['pa'])} -> {hex(end['pa'])}"
        mb_weight = f"{block_bytes / (1024*1024):.2f} MB"

        # Print the aligned row
        print(f"#{idx:<7} | {v_span:<31} | {p_span:<31} | {len(block):<6} | {start['size_str']:<9} | {mb_weight:<11} | {start['ap']:<2}")

    # Summary by aperture: which mappings are actually in VRAM?
    print("-" * 104)
    print("Aperture summary (VL = local VRAM, VP = peer VRAM, SC/SN = system memory):")
    for ap in sorted({p['ap'] for p in pages}):
        sel = [p for p in pages if p['ap'] == ap]
        mb = sum(p['size'] for p in sel) / (1024 * 1024)
        name = APERTURE_NAMES.get(ap, "unknown")
        print(f"  {ap:<2} {name:<20} {len(sel):>6} pages  {mb:>10.2f} MB")

    # VRAM occupancy visible from the page tables: unique local-VRAM frames
    # (aliased mappings counted once) plus the page-table nodes themselves.
    leaf_frames = {(p['pa'], p['size']) for p in pages if p['ap'] == "VL"}
    leaf_mb = sum(sz for _, sz in leaf_frames) / (1024 * 1024)
    node_mb = len(nodes) * PT_NODE_BYTES / (1024 * 1024)
    print("-" * 104)
    print(f"Visible VRAM use: leaf pages {leaf_mb:.2f} MB + "
          f"page-table nodes {node_mb:.2f} MB = {leaf_mb + node_mb:.2f} MB")
    print("(Driver/firmware reservations are not visible here; compare with "
          "nvidia-smi memory.used.)")

    print("="*60)


if __name__ == "__main__":
    # Offline mode: re-run just the contiguity analysis on saved files.
    #   python dump_extract_pt.py --offline   (or: analyze / debug)
    if len(sys.argv) > 1 and sys.argv[1] in ("--offline", "analyze", "debug"):
        analyze_from_saved()
    else:
        run_live_pipeline()