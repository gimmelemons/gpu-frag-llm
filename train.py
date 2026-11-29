"""LoRA fine-tuning of Qwen2.5-1.5B (fp16) as a fragmentation workload.

Training churns memory far more than inference: activations, gradients and
optimizer state have different lifetimes, and batch/sequence sizes vary per
step. Uses synthetic text so no dataset download is needed.

  python train.py --steps 200 --dump-every 25
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --seed 0

Defaults (batch <= 2, seq <= 256) fit in 6 GB. Larger values (e.g.
--max-batch 4 --max-seq 512) mostly OOM: the 152k-token logits tensor dominates,
and steps then show the allocator flushing its cache (a memory-pressure regime).
"""
import argparse
import random

import torch
from frag_hook import Tenant, snapshot
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--dump-every", type=int, default=25, help="pause for a page-table dump every N steps (0 = never)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-seq", type=int, default=256, help="max tokens per sequence")
ap.add_argument("--max-batch", type=int, default=2)
ap.add_argument("--grad-accum", type=int, default=1)
ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, more alloc churn)")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--tenant", default=None, help="name for multi_tenant.py; pauses on its dump requests")
ap.add_argument("--mem-frac", type=float, default=None, help="cap this process to a fraction of VRAM")
ap.add_argument("--auto-dump", action="store_true", help="run frag_monitor.py at each dump point instead of waiting for Enter")
args = ap.parse_args()

name = args.model
tenant = Tenant(args.tenant, args.mem_frac) if args.tenant else None

tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name,
    dtype=torch.float16,   # Turing: no bf16
    device_map="cuda",
    attn_implementation="sdpa",
)
if args.grad_ckpt:
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
# fp16 base weights, fp32 adapters: GradScaler refuses to unscale fp16 grads.
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
model.train()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
scaler = torch.amp.GradScaler("cuda")

def mem(tag):
    s = torch.cuda.memory_stats()
    print(f"[{tag}] allocated={s['allocated_bytes.all.current']/2**20:.0f} MiB  "
          f"peak={s['allocated_bytes.all.peak']/2**20:.0f} MiB  "
          f"reserved={s['reserved_bytes.all.current']/2**20:.0f} MiB  "
          f"inactive_split={s['inactive_split_bytes.all.current']/2**20:.0f} MiB  "
          f"segments={s['segment.all.current']}  "
          f"cudaMallocs={s['segment.all.allocated']}  "
          f"cudaFrees={s['segment.all.freed']}  "
          f"alloc_retries={s['num_alloc_retries']}")

mem("after load")

rng = random.Random(args.seed)
FILLER = "The quick brown fox jumps over the lazy dog while the committee reviews the quarterly report. "
filler_ids = tok(FILLER * 200, add_special_tokens=False)["input_ids"]

def sample_len():
    # Same shape as before (mostly short, some long), clamped to --max-seq.
    r = rng.random()
    if r < 0.5:
        lo, hi = 16, 128
    elif r < 0.85:
        lo, hi = 128, 320
    else:
        lo, hi = 320, 512
    hi = min(hi, args.max_seq)
    return rng.randint(min(lo, hi), hi)

def make_batch():
    bs = rng.randint(1, args.max_batch)
    seqs = []
    for _ in range(bs):
        n = sample_len()
        start = rng.randrange(len(filler_ids) - n)
        seqs.append(filler_ids[start:start + n])
    width = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.full((bs, width), pad, dtype=torch.long)
    mask = torch.zeros((bs, width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    labels = ids.masked_fill(mask == 0, -100)
    return ids.cuda(), mask.cuda(), labels.cuda()

for step in range(args.steps):
    status = ""
    try:
        for _ in range(args.grad_accum):
            ids, mask, labels = make_batch()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.grad_accum
            scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        status = f"loss={loss.item() * args.grad_accum:.3f}"
    except torch.OutOfMemoryError:
        status = "OOM"   # pressure event (allocator flushed its cache and retried); skip step
    opt.zero_grad(set_to_none=True)
    loss = None
    mem(f"step {step} bs={ids.shape[0]} seq={ids.shape[1]} {status}")

    if tenant:
        tenant.checkpoint()
    elif args.dump_every and (step + 1) % args.dump_every == 0:
        torch.cuda.synchronize()
        if args.auto_dump:
            snapshot(f"after step {step}")
        else:
            input(f"--- after step {step} : take page-table dump now, then press Enter to continue ---")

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
