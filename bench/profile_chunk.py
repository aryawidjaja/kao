"""Operator-level profile of steady-state AURA-1.3B chunks (Phase 2: where the chunk time goes).

Runs inside the Modal GPU container. Warm up `--warmup` chunks (cache full from chunk 2), then profile the next
`--profile` chunks with torch.profiler (CUDA + CPU). Writes:
  profiles/<tag>_top_ops.txt   key_averages table sorted by self CUDA time (top 60)
  results/profile_<tag>.json   totals by op family (GEMM, attention, casts/copies, float64 elementwise, other),
                               per-op top list, and metadata
AURA code is used unchanged (Snap Inc. Non-Commercial License); kao only calls it.

Usage: python bench/profile_chunk.py --image media/ref_sample_1.png --audio media/clip1.wav --tag l4_eager
"""

import argparse
import json
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(__file__))
from aura_bench import metadata  # noqa: E402

FAMILIES = [
    ("attention", ("flash", "attention", "fmha", "sdpa", "efficient_attention", "cudnn_attn")),
    ("gemm", ("aten::mm", "aten::addmm", "aten::bmm", "aten::linear", "aten::matmul", "gemm", "cutlass", "sm89_xmma",
              "ampere_", "sm80_xmma")),
    ("conv", ("conv", "cudnn")),
    ("cast_copy", ("aten::_to_copy", "aten::copy_", "aten::to", "aten::clone", "aten::contiguous")),
]


def family(name):
    low = name.lower()
    for fam, keys in FAMILIES:
        if any(k.lower() in low for k in keys):
            return fam
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--profile", type=int, default=2)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    from aura import Aura
    from aura import pipeline as aura_pipeline

    aura = Aura("aura-1.3b", compile=args.compile)
    with torch.no_grad():  # T5 freed after encoding once: memory only, outside the profiled chunks
        ctx = aura.text_encoder([aura_pipeline.DEFAULT_PROMPT], aura.device)
    del aura.text_encoder
    torch.cuda.empty_cache()
    aura.text_encoder = lambda texts, device: ctx

    gen = aura.generate(args.image, args.audio, num_chunks=args.warmup + args.profile, seed=args.seed)
    for _ in range(args.warmup):
        next(gen)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for _ in range(args.profile):
            next(gen)
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    gen.close()

    ka = prof.key_averages()
    os.makedirs("profiles", exist_ok=True)
    with open(f"profiles/{args.tag}_top_ops.txt", "w") as f:
        f.write(ka.table(sort_by="self_cuda_time_total", row_limit=60))

    def cuda_us(e):  # torch 2.8: device_time_total / self_device_time_total
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

    rows = sorted(({"name": e.key, "self_cuda_ms": cuda_us(e) / 1e3, "calls": e.count} for e in ka),
                  key=lambda r: -r["self_cuda_ms"])
    total_cuda_ms = sum(r["self_cuda_ms"] for r in rows)
    fams = {}
    for r in rows:
        fams.setdefault(family(r["name"]), 0.0)
        fams[family(r["name"])] += r["self_cuda_ms"]
    # Kernels touching float64 (RoPE in model.py:57-65): count by input dtype via shapes is costly; report ops with
    # 'Double' in their kernel names plus the aten elementwise ops, as a lower bound.
    f64_ms = sum(r["self_cuda_ms"] for r in rows if "double" in r["name"].lower() or "complex" in r["name"].lower())
    out = {
        "tag": args.tag,
        "metadata": metadata(args),
        "profiled_chunks": args.profile,
        "wall_s": wall_s,
        "wall_ms_per_chunk": 1e3 * wall_s / args.profile,
        "self_cuda_ms_total_per_chunk": total_cuda_ms / args.profile,
        "family_ms_per_chunk": {k: v / args.profile for k, v in sorted(fams.items(), key=lambda kv: -kv[1])},
        "float64_named_kernels_ms_per_chunk_lower_bound": f64_ms / args.profile,
        "top_ops": rows[:40],
        "note": "self CUDA time of profiler events; kernel and aten-op rows can overlap, so family totals are an "
                "attribution aid, not an exact partition. Profiler overhead inflates wall time.",
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/profile_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ["wall_ms_per_chunk", "family_ms_per_chunk"]}, indent=1))
    return out


if __name__ == "__main__":
    assert family("aten::addmm") == "gemm" and family("aten::_to_copy") == "cast_copy"
    assert family("pytorch_flash::flash_fwd_kernel") == "attention"
    out = main()
    assert out["self_cuda_ms_total_per_chunk"] > 0 and out["top_ops"], "profile must contain CUDA time"
    print("ok")
