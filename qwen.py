import argparse
import random

import torch

from frag_hook import Tenant, snapshot
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--requests", type=int, default=200, help="number of generate() calls")
ap.add_argument("--dump-every", type=int, default=25, help="pause for a page-table dump every N requests (0 = never)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--max-prompt", type=int, default=2048, help="max prompt tokens per sequence")
ap.add_argument("--max-batch", type=int, default=4)
ap.add_argument("--max-new", type=int, default=256)
ap.add_argument("--tenant", default=None, help="name for multi_tenant.py; pauses on its dump requests")
ap.add_argument("--mem-frac", type=float, default=None, help="cap this process to a fraction of VRAM")
ap.add_argument("--auto-dump", action="store_true", help="run frag_monitor.py at each dump point instead of waiting for Enter")
args = ap.parse_args()

name = args.model   # 7B 4-bit is too big for 6 GB; use 1.5B/0.5B when sharing the GPU
tenant = Tenant(args.tenant, args.mem_frac) if args.tenant else None

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # bfloat16 if your GPU supports it
    bnb_4bit_use_double_quant=True,
)

tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = "left"   # required for batched generation
model = AutoModelForCausalLM.from_pretrained(
    name,
    quantization_config=bnb,
    device_map="cuda",
    attn_implementation="sdpa",
)

def mem(tag):
    s = torch.cuda.memory_stats()
    print(f"[{tag}] allocated={s['allocated_bytes.all.current']/2**20:.0f} MiB  "
          f"reserved={s['reserved_bytes.all.current']/2**20:.0f} MiB  "
          f"inactive_split={s['inactive_split_bytes.all.current']/2**20:.0f} MiB  "
          f"segments={s['segment.all.current']}  "
          f"cudaMallocs={s['segment.all.allocated']}  "
          f"cudaFrees={s['segment.all.freed']}  "
          f"alloc_retries={s['num_alloc_retries']}")

mem("after load")

rng = random.Random(args.seed)
FILLER = "The quick brown fox jumps over the lazy dog while the committee reviews the quarterly report. "

def make_prompt(n_tokens):
    """Text of roughly n_tokens tokens (repeat filler, then trim by tokens)."""
    ids = tok(FILLER * (n_tokens // 10 + 2), add_special_tokens=False)["input_ids"][:n_tokens]
    return "Summarize the following text:\n" + tok.decode(ids)

def sample_len():
    # Realistic-ish: mostly short chat turns, some medium, a few long contexts.
    r = rng.random()
    if r < 0.6:
        return rng.randint(8, 128)
    if r < 0.9:
        return rng.randint(128, 768)
    return rng.randint(768, args.max_prompt)

for i in range(args.requests):
    bs = min(rng.choice([1, 1, 1, 2, 4]), args.max_batch)
    lens = [sample_len() for _ in range(bs)]
    max_new = rng.choice([16, 64, 128, args.max_new])
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": make_prompt(n)}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for n in lens
    ]
    inputs = tok(texts, return_tensors="pt", padding=True).to("cuda")
    n_in = inputs["input_ids"].shape[1]
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        status = f"out={out.shape[1] - n_in}"
    except torch.OutOfMemoryError:
        status = "OOM"   # a real pressure event; the allocator has already retried
    del inputs
    out = None
    mem(f"req {i} bs={bs} in={n_in} new={max_new} {status}")

    if tenant:
        tenant.checkpoint()
    elif args.dump_every and (i + 1) % args.dump_every == 0:
        torch.cuda.synchronize()
        if args.auto_dump:
            snapshot(f"after request {i}")
        else:
            input(f"--- after request {i} : take page-table dump now, then press Enter to continue ---")

mem("done")
torch.cuda.synchronize()
if tenant:
    tenant.done()
elif args.auto_dump:
    snapshot("final")
else:
    # <-- trigger your page-table dump here
    print("Press Enter and allocations of this batch will be freed...")
    input()
