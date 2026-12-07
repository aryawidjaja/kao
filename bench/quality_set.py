"""Quality set for the optimisation ladder: same inputs, one cumulative change per configuration.

Inputs: --images x --audios x --seeds (default 3 x 2 x 2 = 12 clips), --chunks chunks each (6 -> 93 frames, 5.8 s).
Configurations (cumulative, in this order; eager, so numerics are not mixed with torch.compile fusion):
  ref     AURA as released + bf16_linear (bit-identical to released, results/quality_l40s_bf16_linear.json)
  vae     + vae_fuse_norm_silu, vae_channels_last
  sage    + sage_attention
  steps3  + 3 steps (1000, 498, 255)
  steps2  + 2 steps (1000, 255)
Each clip is written with its driving audio to --out/<config>/<image>_<audio>_s<seed>.mp4 on the Modal work Volume
(generated video stays on Modal). Per clip we also record a sharpness proxy: mean variance of the Laplacian of the
grey centre crop (central 50% of the frame, where these portraits' faces are). This is NOT the paper's face-aligned
sharpness (RetinaFace + ArcFace alignment, arXiv 2611.26540 A.9); it is labelled as a proxy.
Lip-sync is scored afterwards by bench/syncnet_eval.py (kao-metrics app) on the same files.

Usage: python bench/quality_set.py --out /work/qset --tag v1
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, preencode_t5, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402

LADDER = [("ref", ["bf16_linear"]), ("vae", ["vae_fuse_norm_silu", "vae_channels_last"]), ("sage", ["sage_attention"]),
          ("steps3", ["steps3"]), ("steps2", ["steps2"])]


def sharpness(frames_u8):
    """frames_u8: [3, T, H, W] uint8 -> mean Laplacian variance of the grey centre crop."""
    x = frames_u8.float().mean(dim=0)  # [T, H, W]
    t, h, w = x.shape
    x = x[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4][:, None]
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = torch.nn.functional.conv2d(x, k)
    return float(lap.var(dim=(1, 2, 3)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="media/ref_sample_1.png,media/ref_sample_2.png,media/ref_sample_3.png")
    p.add_argument("--audios", default="media/clip1.wav,media/clip4.wav")
    p.add_argument("--seeds", default="42,1042")
    p.add_argument("--chunks", type=int, default=6)
    p.add_argument("--configs", default="ref,vae,sage,steps3,steps2")
    p.add_argument("--out", default="/work/qset")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    from aura import Aura
    from aura import pipeline as aura_pipeline

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b")
    images, audios = args.images.split(","), args.audios.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    wanted = args.configs.split(",")
    out = {"tag": args.tag, "metadata": metadata(argparse.Namespace(seed=seeds)), "config": vars(args),
           "sharpness_note": "mean Laplacian variance of grey centre crop (proxy, not the paper's metric)",
           "configs": {}}
    for name, patches in LADDER:
        info = apply_patches(aura, patches)
        if name not in wanted:
            continue
        rows, t0 = [], time.perf_counter()
        os.makedirs(f"{args.out}/{name}", exist_ok=True)
        for img in images:
            for aud in audios:
                for seed in seeds:
                    chunks = list(aura.generate(img, aud, num_chunks=args.chunks, seed=seed))
                    u8 = torch.cat([((c.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for c in chunks], dim=1)
                    stem = f"{os.path.basename(img)[:-4]}_{os.path.basename(aud)[:-4]}_s{seed}"
                    path = f"{args.out}/{name}/{stem}.mp4"
                    save_clip(path, chunks, aura.fps, aud, 60)
                    rows.append({"clip": stem, "path": path, "frames": int(u8.shape[1]), "sharpness": sharpness(u8)})
        out["configs"][name] = {"patches_cumulative": info, "steps": list(aura.cfg.denoising_steps), "clips": rows,
                                "wall_s": time.perf_counter() - t0}
        print(name, "mean sharpness", sum(r["sharpness"] for r in rows) / len(rows), "clips", len(rows))
    os.makedirs("results", exist_ok=True)
    with open(f"results/qset_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    flat = torch.full((3, 2, 64, 64), 128, dtype=torch.uint8)
    assert sharpness(flat) == 0.0
    noisy = torch.randint(0, 255, (3, 2, 64, 64), dtype=torch.uint8)
    assert sharpness(noisy) > 100.0
    out = main()
    n = len(out["config"]["images"].split(",")) * len(out["config"]["audios"].split(",")) * len(out["config"]["seeds"].split(","))
    assert all(len(c["clips"]) == n for c in out["configs"].values())
    print("ok")
