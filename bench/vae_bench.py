"""Wan2.1 VAE causal decode microbenchmark, as AURA-1.3B runs it (one chunk = 4 latent frames -> 16 frames).

Loads only the VAE (0.5 GB). Decodes a fixed sequence of random latent chunks through AURA's own `Aura.decode`
(called on a minimal stand-in object, so AURA's code runs unchanged; it is Snap Inc. Non-Commercial licensed and not
copied here). Variants, one change each, compared against the eager reference output of the same latents:
  eager            AURA as released (bf16 autocast, NCDHW)
  group1           one latent frame per decoder call (upstream Wan's loop) instead of AURA's 4 (configs.py:57)
  channels_last    decoder Conv3d weights in torch.channels_last_3d (cumulative with group1 when listed after it)
  compile          torch.compile of each decoder residual/conv module (dynamic=False)
Reports per-chunk decode GPU time (CUDA events) p50/p95/max over steady chunks, peak memory, and max abs / PSNR
difference of the decoded frames vs eager.

Usage: python bench/vae_bench.py --chunks 10 --tag l40s
"""

import argparse
import dataclasses
import json
import os
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, pct  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402


def make_decoder():
    from huggingface_hub import snapshot_download

    from aura.configs import CONFIGS
    from aura.pipeline import Aura
    from aura.wan.vae2_1 import Wan2_1_VAE

    cfg = CONFIGS["aura-1.3b"]
    wan_dir = snapshot_download(cfg.wan_repo, allow_patterns=[cfg.vae])
    vae = Wan2_1_VAE(vae_pth=f"{wan_dir}/{cfg.vae}", dtype=cfg.vae_dtype, device=torch.device("cuda"))
    cfg = dataclasses.replace(cfg)  # private copy: variants may change vae_decode_group
    stand_in = types.SimpleNamespace(vae=vae, cfg=cfg)
    return vae, (lambda lat, first: Aura.decode(stand_in, lat, first)), cfg, stand_in


def run(decode, vae, latents):
    vae.model.clear_cache()
    times, outs = [], []
    for i, lat in enumerate(latents):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.no_grad():
            video = decode(lat, i == 0)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
        outs.append(((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu())
    vae.model.clear_cache()
    return times, outs


def diff(a, b):
    mse = float(np.mean([((x.float() - y.float()) ** 2).mean().item() for x, y in zip(a, b)]))
    return {"max_abs_px": int(max((x.int() - y.int()).abs().max() for x, y in zip(a, b))),
            "psnr_db": float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, default=10)
    p.add_argument("--size", type=int, default=576)
    p.add_argument("--variants", default="eager,vae_channels_last,vae_bf16,vae_fuse_norm_silu",
                   help="eager first, then patch names from aura_patches (cumulative, in order)")
    p.add_argument("--profile", action="store_true", help="profile 2 steady chunks after the last variant")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    vae, decode, cfg, stand_in = make_decoder()
    g = torch.Generator("cuda").manual_seed(0)
    lat_hw = args.size // 8
    latents = [torch.randn(16, 4, lat_hw, lat_hw, generator=g, device="cuda") for _ in range(args.chunks)]

    out = {"tag": args.tag, "metadata": metadata(argparse.Namespace(seed=0)), "config": vars(args), "variants": {}}
    ref_frames = None
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if name != "eager":  # cumulative: each listed patch is added on top of the previous ones
            for patch in name.split("+"):
                apply_patches(stand_in, [patch])
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        warm_times, _ = run(decode, vae, latents[:3])  # warm-up (and compile)
        warm_s = time.perf_counter() - t0
        times, frames = run(decode, vae, latents)
        res = {"warmup_s": warm_s, "warmup_ms": warm_times, "chunk_ms_steady": pct(times[1:]), "chunk_ms_all": times,
               "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30}
        if ref_frames is None:
            ref_frames = frames
            res["vs_eager"] = {"max_abs_px": 0, "psnr_db": float("inf")}
        else:
            res["vs_eager"] = diff(ref_frames, frames)
        out["variants"][name] = res
        print(f"{name:14s} steady p50 {res['chunk_ms_steady']['p50']:8.1f} ms  max {res['chunk_ms_steady']['max']:8.1f}"
              f"  peak {res['peak_memory_gib']:.2f} GiB  vs eager {res['vs_eager']}")
    if args.profile:  # operator breakdown of 2 steady chunks with the last variant applied
        from torch.profiler import ProfilerActivity, profile

        vae.model.clear_cache()
        with torch.no_grad():
            decode(latents[0], True)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for lat in latents[1:3]:
                    decode(lat, False)
                torch.cuda.synchronize()
        vae.model.clear_cache()
        ka = prof.key_averages()
        rows = sorted(({"name": e.key[:160], "self_cuda_ms_per_chunk": (getattr(e, "self_device_time_total", 0)
                        or getattr(e, "self_cuda_time_total", 0)) / 2e3, "calls_per_chunk": e.count / 2} for e in ka),
                      key=lambda r: -r["self_cuda_ms_per_chunk"])
        out["profile_top_kernels"] = rows[:30]
        for r in rows[:20]:
            print(f"{r['self_cuda_ms_per_chunk']:8.1f} ms/chunk {r['calls_per_chunk']:7.0f} calls  {r['name'][:110]}")
    os.makedirs("results", exist_ok=True)
    with open(f"results/vae_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    out = main()
    v = out["variants"]
    assert "eager" in v and v["eager"]["chunk_ms_steady"]["n"] == out["config"]["chunks"] - 1
    assert all(len(x["chunk_ms_all"]) == out["config"]["chunks"] for x in v.values())
    print("ok")
