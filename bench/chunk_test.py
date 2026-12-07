"""Smaller chunks at inference time: does AURA-1.3B stay stable with 2- or 1-latent-frame chunks?

AURA was trained on 4-latent-frame chunks (1.0 s at 16 fps). A chunk cannot start before its audio exists, so the
chunk length is the floor of the face's lag. This renders the same inputs with each chunk variant (bench/aura_patches.py
fpb*) at 4 denoising steps, eager, and measures:
  boundary_jump_ratio  mean |frame_t - frame_{t-1}| at chunk boundaries / the same inside chunks (1.0 = seamless;
                       large = visible jumps between chunks, the "temporal instability" other systems reported)
  sharpness            Laplacian variance of the grey centre crop (proxy, as in bench/quality_set.py)
  dit_ms_per_video_s   DiT GPU time per second of video (CUDA events), and per chunk
Clips go to --out (Modal work Volume); a 5-frame strip per clip is written to media/generated/ for a visual check.
SyncNet is scored afterwards with bench/syncnet_eval.py.

Usage: python bench/chunk_test.py --variants base,fpb2w2,fpb2w3,fpb1w4,fpb1w8 --tag v1
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, preencode_t5, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402
from quality_set import sharpness  # noqa: E402


def boundary_ratio(u8, first_chunk_frames, chunk_frames):
    """u8 [3, T, H, W] -> jump at chunk boundaries / jump inside chunks (grey, mean abs diff)."""
    g = u8.float().mean(dim=0)
    d = (g[1:] - g[:-1]).abs().mean(dim=(1, 2)).numpy()  # d[i] = |f_{i+1} - f_i|
    t = g.shape[0]
    starts = list(range(first_chunk_frames, t, chunk_frames))  # first frame index of each later chunk
    b = [d[s - 1] for s in starts if 1 <= s < t]
    inside = [d[i] for i in range(len(d)) if (i + 1) not in starts]
    return float(np.mean(b) / np.mean(inside)), float(np.mean(b)), float(np.mean(inside))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="base,fpb2w2,fpb2w3,fpb1w4,fpb1w8")
    p.add_argument("--images", default="media/ref_sample_3.png,media/ref_sample_2.png")
    p.add_argument("--audios", default="media/clip1.wav,media/clip4.wav")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/work/chunks")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    from aura import Aura
    from aura import pipeline as aura_pipeline

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b")
    apply_patches(aura, ["bf16_linear"])
    base_cfg = (aura.cfg.frames_per_block, aura.cfg.kv_window)
    dit = []
    orig_forward = aura.model.forward

    def timed_forward(*a, **k):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = orig_forward(*a, **k)
        e.record()
        dit.append((s, e))
        return out

    aura.model.forward = timed_forward
    out = {"tag": args.tag, "metadata": metadata(args), "config": vars(args), "variants": {}}
    for v in args.variants.split(","):
        aura.cfg.frames_per_block, aura.cfg.kv_window = base_cfg
        info = {} if v == "base" else apply_patches(aura, [v])
        fpb = aura.cfg.frames_per_block
        chunk_frames = 4 * fpb
        first_frames = chunk_frames - 3
        n_chunks = int(np.ceil(args.seconds * aura.fps / chunk_frames))
        rows = []
        os.makedirs(f"{args.out}/{v}", exist_ok=True)
        for img in args.images.split(","):
            for aud in args.audios.split(","):
                dit.clear()
                chunks = list(aura.generate(img, aud, num_chunks=n_chunks, seed=args.seed))
                torch.cuda.synchronize()
                dit_ms = sum(s.elapsed_time(e) for s, e in dit)
                u8 = torch.cat([((c.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for c in chunks], dim=1)
                ratio, b, inside = boundary_ratio(u8, first_frames, chunk_frames)
                stem = f"{os.path.basename(img)[:-4]}_{os.path.basename(aud)[:-4]}"
                save_clip(f"{args.out}/{v}/{stem}.mp4", chunks, aura.fps, aud, 60)
                # 5-frame strip (every ~1.2 s) for a visual check
                idx = np.linspace(4, u8.shape[1] - 1, 5).astype(int)
                strip = torch.cat([u8[:, i] for i in idx], dim=2)  # [3, H, 5W]
                strip = torch.nn.functional.interpolate(strip[None].float(), scale_factor=0.5)[0].byte()
                os.makedirs("media/generated", exist_ok=True)
                import imageio.v3 as iio

                iio.imwrite(f"media/generated/strip_{args.tag}_{v}_{stem}.png", strip.permute(1, 2, 0).numpy())
                rows.append({"clip": stem, "frames": int(u8.shape[1]), "boundary_jump_ratio": ratio,
                             "boundary_jump": b, "inside_jump": inside, "sharpness": sharpness(u8),
                             "dit_ms_total": dit_ms, "dit_ms_per_chunk": dit_ms / n_chunks,
                             "dit_ms_per_video_s": dit_ms / (u8.shape[1] / aura.fps)})
        out["variants"][v] = {"patch": info, "latent_frames_per_chunk": fpb, "kv_window": aura.cfg.kv_window,
                              "chunk_seconds": chunk_frames / aura.fps, "clips": rows,
                              "mean": {k: float(np.mean([r[k] for r in rows])) for k in
                                       ("boundary_jump_ratio", "sharpness", "dit_ms_per_chunk", "dit_ms_per_video_s")}}
        m = out["variants"][v]["mean"]
        print(f"{v:8s} chunk {chunk_frames / aura.fps:.2f}s  seam ratio {m['boundary_jump_ratio']:.2f}  sharp "
              f"{m['sharpness']:.1f}  DiT/chunk {m['dit_ms_per_chunk']:.0f} ms  DiT per video-s "
              f"{m['dit_ms_per_video_s']:.0f} ms (eager)")
    os.makedirs("results", exist_ok=True)
    with open(f"results/chunk_test_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    u = torch.zeros(3, 9, 4, 4, dtype=torch.uint8)
    u[:, 5:] = 100  # one big jump between frame 4 and 5 (a boundary when the first chunk has 5 frames)
    r, b, i = boundary_ratio(u, 5, 4)
    assert b > 0 and i == 0.0 or r > 1.0
    out = main()
    assert all(len(v["clips"]) > 0 for v in out["variants"].values())
    print("ok")
