"""Hooks a workload script calls to cooperate with the fragmentation tools.

snapshot(label)   single-tenant: run one frag_monitor.py dump from inside the script.
Tenant(name)      multi-tenant: obey pause requests from multi_tenant.py so all
                  tenants are quiescent while the VRAM dump is taken, and report
                  this process's CUDA segment VAs so the dump can be attributed.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def snapshot(label, outdir="frag_out"):
    """Blocking dump + extract + measure. Never raises: a failed snapshot must not kill the run."""
    print(f"--- snapshot: {label} ---", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "frag_monitor.py"),
                        "--outdir", os.path.join(HERE, outdir)], cwd=HERE)
    if r.returncode != 0:
        print(f"snapshot failed (exit {r.returncode}); continuing", file=sys.stderr, flush=True)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)                       # readers never see a partial file


def torch_segments():
    """(address, size) of every segment PyTorch's caching allocator holds from the driver."""
    import torch
    return [(s["address"], s["total_size"]) for s in torch.cuda.memory_snapshot()]


def torch_stats():
    import torch
    s = torch.cuda.memory_stats()
    return {"allocated_MB": s.get("allocated_bytes.all.current", 0) / 2**20,
            "reserved_MB": s.get("reserved_bytes.all.current", 0) / 2**20,
            "segments": s.get("segment.all.current", 0),
            "alloc_retries": s.get("num_alloc_retries", 0)}


class Tenant:
    """Rendezvous with multi_tenant.py through files in $MT_DIR.

    Controller writes <dir>/pause containing an epoch number. At its next
    checkpoint() each tenant synchronizes, writes <dir>/<name>.json (epoch,
    segment VAs, allocator stats) and blocks until the pause file is gone or
    carries a different epoch. No-op when $MT_DIR is unset, so scripts still
    run standalone."""

    def __init__(self, name, mem_frac=None, segments=torch_segments, stats=torch_stats,
                 sync=None):
        self.name = name
        self.dir = os.environ.get("MT_DIR")
        self.segments, self.stats = segments, stats
        self.sync = sync
        self.last_epoch = None
        if mem_frac:
            import torch
            torch.cuda.set_per_process_memory_fraction(mem_frac)
        if self.dir:
            _write_json(os.path.join(self.dir, f"{name}.json"),
                        {"name": name, "pid": os.getpid(), "epoch": None, "state": "running"})

    def _pause_epoch(self):
        try:
            with open(os.path.join(self.dir, "pause")) as f:
                return f.read().strip() or None
        except FileNotFoundError:
            return None

    def _report(self, epoch, state):
        _write_json(os.path.join(self.dir, f"{self.name}.json"),
                    {"name": self.name, "pid": os.getpid(), "epoch": epoch, "state": state,
                     "time": time.time(), "segments": self.segments(), "stats": self.stats()})

    def checkpoint(self):
        if not self.dir:
            return
        epoch = self._pause_epoch()
        if epoch is None or epoch == self.last_epoch:
            return
        if self.sync:
            self.sync()
        else:
            import torch
            torch.cuda.synchronize()
        self._report(epoch, "paused")
        self.last_epoch = epoch
        while self._pause_epoch() == epoch:
            time.sleep(0.05)

    def done(self):
        """Call before exit; the controller stops waiting for this tenant."""
        if self.dir:
            _write_json(os.path.join(self.dir, f"{self.name}.json"),
                        {"name": self.name, "pid": os.getpid(), "epoch": None, "state": "done"})
