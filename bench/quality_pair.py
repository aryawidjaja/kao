"""Matched-input quality check for one optimisation (Tier A of docs/research/eval_protocol.md).

In one process on the GPU: run the released AURA-1.3B pipeline (reference) with seed S, again with seed S
(determinism / numeric floor), with seed S+1000 (seed floor), then apply the patches and run with seed S.
Per chunk it compares the final latents x0 (input of the VAE decode) and the displayed uint8 frames:
latent relative L1, latent cosine, frame PSNR (dB) and max abs pixel difference. A change is "exact" if it matches
the reference like the determinism rerun does, and "within floor" if it stays far below the seed floor.
AURA code is used unchanged (Snap Inc. Non-Commercial License); kao only calls and wraps it.

Usage: python bench/quality_pair.py --image media/ref_sample_1.png --audio media/clip1.wav --chunks 8 \
           --patches bf16_linear --tag l4_bf16_linear
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402


def capture(aura, image, audio, chunks, seed):
    lat, frames = [], []
    orig = aura.decode

    def decode(latents, first):
        lat.append(latents.detach().float().cpu())
        return orig(latents, first)

    aura.decode = decode
    try:
        for video in aura.generate(image, audio, num_chunks=chunks, seed=seed):
            frames.append(((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8))
    finally:
        aura.decode = orig
    return lat, frames


def compare(ref, other):
    (la, fa), (lb, fb) = ref, other
    rows = []
    for i, (a, b, x, y) in enumerate(zip(la, lb, fa, fb)):
        rel_l1 = float((a - b).abs().sum() / a.abs().sum())
        cos = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        mse = float(((x.float() - y.float()) ** 2).mean())
        psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))
        rows.append({"chunk": i, "latent_rel_l1": rel_l1, "latent_cos": cos, "psnr_db": psnr,
                     "max_abs_px": int((x.int() - y.int()).abs().max())})
    finite = [r["psnr_db"] for r in rows if np.isfinite(r["psnr_db"])]
    return {"per_chunk": rows,
            "latent_rel_l1_mean": float(np.mean([r["latent_rel_l1"] for r in rows])),
            "latent_cos_min": float(min(r["latent_cos"] for r in rows)),
            "psnr_db_min": float(min(finite)) if finite else float("inf"),
            "psnr_db_mean_finite": float(np.mean(finite)) if finite else float("inf"),
            "identical_chunks": int(sum(r["max_abs_px"] == 0 for r in rows))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patches", required=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    from aura import Aura
    from aura import pipeline as aura_pipeline

    aura = Aura("aura-1.3b", compile=args.compile)
    with torch.no_grad():  # T5 freed after one encode: memory only, same embedding for every run below
        ctx = aura.text_encoder([aura_pipeline.DEFAULT_PROMPT], aura.device)
    del aura.text_encoder
    torch.cuda.empty_cache()
    aura.text_encoder = lambda texts, device: ctx

    ref = capture(aura, args.image, args.audio, args.chunks, args.seed)
    rerun = capture(aura, args.image, args.audio, args.chunks, args.seed)
    floor = capture(aura, args.image, args.audio, args.chunks, args.seed + 1000)
    info = apply_patches(aura, [x.strip() for x in args.patches.split(",")])
    variant = capture(aura, args.image, args.audio, args.chunks, args.seed)

    out = {
        "tag": args.tag,
        "metadata": metadata(args),
        "config": vars(args),
        "patches": info,
        "resolution": {"width": int(ref[1][0].shape[3]), "height": int(ref[1][0].shape[2])},
        "determinism_rerun_vs_ref": compare(ref, rerun),
        "seed_floor_vs_ref": compare(ref, floor),
        "variant_vs_ref": compare(ref, variant),
    }
    os.makedirs("results", exist_ok=True)
    path = f"results/quality_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for k in ("determinism_rerun_vs_ref", "seed_floor_vs_ref", "variant_vs_ref"):
        s = out[k]
        print(f"{k:28s} relL1 {s['latent_rel_l1_mean']:.2e}  cos_min {s['latent_cos_min']:.6f}  "
              f"psnr_min {s['psnr_db_min']:.2f}  identical {s['identical_chunks']}/{args.chunks}")
    print("wrote", path)
    return out


if __name__ == "__main__":
    a = [torch.ones(2, 2)]
    fr = [torch.full((3, 1, 2, 2), 100, dtype=torch.uint8)]
    same = compare((a, fr), (a, fr))
    assert same["identical_chunks"] == 1 and same["latent_rel_l1_mean"] == 0.0
    out = main()
    floor_l1 = out["seed_floor_vs_ref"]["latent_rel_l1_mean"]
    assert floor_l1 > 0, "a different seed must change the output"
    assert out["variant_vs_ref"]["latent_rel_l1_mean"] < floor_l1, "variant should be closer to ref than a new seed"
    print("ok")
