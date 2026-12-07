"""Quality of 2 vs 4 denoising steps in the SERVED face configuration (0.5 s chunks), matched inputs.

Served configuration (app/modal_app.py on H100, app/server.py): AURA-1.3B, torch.compile, patches
bf16_linear,vae_fuse_norm_silu,vae_channels_last (no SageAttention on H100), chunk patch fpb2w2 (2 latent frames =
8 video frames = 0.5 s per chunk, first chunk 5 frames, KV window 2). This script runs that on one GPU with
Aura.generate (the serial FaceEngine is bit-identical to it, results/engine_selftest_l40s.json) on the quality-set
inputs of bench/quality_set.py: 3 images x 2 audios x 2 seeds, 12 chunks per clip = 93 frames = 5.8 s (the same
93 frames as the 1 s-chunk quality set). --sage adds sage_attention to both arms (L40S only).

Arms: s4 = 4 steps (1000, 745, 498, 255), s2 = 2 steps (1000, 255). Same process, same compiled model.
Per clip: sharpness proxy (bench/quality_set.py), temporal proxies (seam ratio from bench/chunk_test.py; mean
|frame diff|; jitter = mean |f[t+1] - 2 f[t] + f[t-1]|, grey, centre crop), and matched-input distances to the s4
clip with the same seed: latent rel L1 / cosine (x0 before VAE), PSNR and SSIM (grey, full frame and centre crop).
Floors: seed floor = s4 seed 1042 vs s4 seed 42 (same inputs); numeric floor = s4 rerun of one clip, same seed.
Clips (with audio) go to --out/<arm>/ on the Modal work Volume for SyncNet (bench/syncnet_eval.py); small frame
strips go to results/strip_<tag>_*.png. AURA code is used unchanged (Snap Inc. Non-Commercial License).

Usage: python bench/quality_served_steps.py --tag l40s_fpb2w2_steps2 [--sage]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402
from chunk_test import boundary_ratio  # noqa: E402
from quality_set import sharpness  # noqa: E402

STEPS = {"s4": (1000, 745, 498, 255), "s2": (1000, 255)}


def grey(u8):
    """[3, T, H, W] uint8 -> [T, H, W] float32 grey."""
    return u8.float().mean(dim=0)


def centre(x):
    h, w = x.shape[-2:]
    return x[..., h // 4: 3 * h // 4, w // 4: 3 * w // 4]


def temporal(u8):
    g = centre(grey(u8))
    d1 = (g[1:] - g[:-1]).abs().mean(dim=(1, 2))
    d2 = (g[2:] - 2 * g[1:-1] + g[:-2]).abs().mean(dim=(1, 2))
    return float(d1.mean()), float(d2.mean())


def _gauss(n=11, sigma=1.5):
    x = torch.arange(n, dtype=torch.float32) - n // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, n, n)


def ssim(a, b):
    """Per-frame SSIM of grey frames a, b [T, H, W] in 0..255 (Wang et al. 2004, 11x11 Gaussian, sigma 1.5,
    valid region). Returns [T]."""
    k = _gauss().to(a.device)
    a, b = a[:, None], b[:, None]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = F.conv2d(a, k), F.conv2d(b, k)
    saa = F.conv2d(a * a, k) - mu_a ** 2
    sbb = F.conv2d(b * b, k) - mu_b ** 2
    sab = F.conv2d(a * b, k) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.mean(dim=(1, 2, 3))


def psnr(a, b):
    mse = ((a - b) ** 2).mean(dim=(1, 2))
    return 10 * torch.log10(255.0 ** 2 / mse.clamp(min=1e-10))


def compare(ref, other, dev):
    """ref/other = (latents [chunks], u8 [3, T, H, W]) -> matched-input distances."""
    (la, ua), (lb, ub) = ref, other
    rel = [float((a - b).abs().sum() / a.abs().sum()) for a, b in zip(la, lb)]
    cos = [float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(la, lb)]
    ga, gb = grey(ua).to(dev), grey(ub).to(dev)
    p_full, p_c = psnr(ga, gb), psnr(centre(ga), centre(gb))
    s_full, s_c = ssim(ga, gb), ssim(centre(ga), centre(gb))
    return {"latent_rel_l1_mean": float(np.mean(rel)), "latent_rel_l1_per_chunk": rel, "latent_cos_min": float(min(cos)),
            "psnr_db_mean": float(p_full.mean()), "psnr_db_min": float(p_full.min()),
            "psnr_centre_db_mean": float(p_c.mean()), "ssim_mean": float(s_full.mean()),
            "ssim_centre_mean": float(s_c.mean()), "identical_frames": int((ua == ub).transpose(0, 1).flatten(1).all(dim=1).sum()), "max_abs_px": int((ua.int() - ub.int()).abs().max())}


def capture(aura, image, audio, chunks, seed):
    lat, frames, ready = [], [], []
    orig = aura.decode

    def decode(latents, first):
        lat.append(latents.detach().float().cpu())
        return orig(latents, first)

    aura.decode = decode
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for video in aura.generate(image, audio, num_chunks=chunks, seed=seed):
            frames.append(video)
            ready.append(time.perf_counter() - t0)
    finally:
        aura.decode = orig
    u8 = torch.cat([((c.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for c in frames], dim=1)
    return lat, u8, frames, ready


def strip(rows, idx, scale, crop=None):
    """rows: list of u8 [3, T, H, W] -> image [H', W', 3] uint8 with one row per clip, frames idx side by side."""
    out = []
    for u8 in rows:
        fr = [u8[:, i] for i in idx]
        if crop:
            (y0, y1), (x0, x1) = crop
            fr = [f[:, y0:y1, x0:x1] for f in fr]
        r = torch.cat(fr, dim=2)
        out.append(F.interpolate(r[None].float(), scale_factor=scale, mode="area")[0].round().byte())
    return torch.cat(out, dim=1).permute(1, 2, 0).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="media/ref_sample_1.png,media/ref_sample_2.png,media/ref_sample_3.png")
    p.add_argument("--audios", default="media/clip1.wav,media/clip4.wav")
    p.add_argument("--seeds", default="42,1042")
    p.add_argument("--chunks", type=int, default=12)
    p.add_argument("--patches", default="bf16_linear,vae_fuse_norm_silu,vae_channels_last")
    p.add_argument("--chunk-patch", default="fpb2w2")
    p.add_argument("--sage", action="store_true", help="add sage_attention (L40S/sm_89 only)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--out", default="/work/qset_fpb2w2")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    args.compile = not args.no_compile
    import imageio.v3 as iio
    from engine import build

    patches = args.patches + (",sage_attention" if args.sage else "")
    t_load = time.perf_counter()
    aura, info = build(argparse.Namespace(patches=patches, compile=args.compile, steps=4))
    info.update(apply_patches(aura, [args.chunk_patch]))  # as app/server.py, before any generate
    load_s = time.perf_counter() - t_load
    images, audios = args.images.split(","), args.audios.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    dev = aura.device

    t_warm = time.perf_counter()  # compile both step counts before anything is kept
    for arm in ("s4", "s2"):
        aura.cfg.denoising_steps = STEPS[arm]
        capture(aura, images[0], audios[0], 4, 7)
    warm_s = time.perf_counter() - t_warm

    clips, store = {}, {}
    for arm in ("s4", "s2"):
        aura.cfg.denoising_steps = STEPS[arm]
        os.makedirs(f"{args.out}/{arm}", exist_ok=True)
        for img in images:
            for aud in audios:
                for seed in seeds:
                    stem = f"{os.path.basename(img)[:-4]}_{os.path.basename(aud)[:-4]}_s{seed}"
                    lat, u8, chunks, ready = capture(aura, img, aud, args.chunks, seed)
                    path = f"{args.out}/{arm}/{stem}.mp4"
                    save_clip(path, chunks, aura.fps, aud, 60)
                    fpc = 4 * aura.cfg.frames_per_block
                    ratio, b, inside = boundary_ratio(u8, fpc - 3, fpc)
                    d1, d2 = temporal(u8)
                    gaps = np.diff([0.0] + ready)
                    clips.setdefault(arm, []).append({
                        "clip": stem, "path": path, "frames": int(u8.shape[1]),
                        "width": int(u8.shape[3]), "height": int(u8.shape[2]), "sharpness": sharpness(u8),
                        "seam_ratio": ratio, "seam_jump": b, "inside_jump": inside, "frame_diff_centre": d1,
                        "jitter_centre": d2, "nan_or_flat": bool(u8.float().std() < 5.0),
                        "wall_ms_per_chunk_p50_unpaced_incl_cpu_copy": float(np.median(gaps[1:]) * 1000)})
                    store[(arm, stem)] = (lat, u8)
                    print(arm, stem, f"sharp {clips[arm][-1]['sharpness']:.1f} seam {ratio:.2f}", flush=True)

    # numeric floor: rerun one s4 clip with the same seed
    aura.cfg.denoising_steps = STEPS["s4"]
    lat, u8, _, _ = capture(aura, images[0], audios[0], args.chunks, seeds[0])
    stem0 = f"{os.path.basename(images[0])[:-4]}_{os.path.basename(audios[0])[:-4]}_s{seeds[0]}"
    numeric = compare(store[("s4", stem0)], (lat, u8), dev)

    pairs = {"s2_vs_s4_same_seed": [], "s4_seed_floor": [], "s2_seed_pair": []}
    for img in images:
        for aud in audios:
            base = f"{os.path.basename(img)[:-4]}_{os.path.basename(aud)[:-4]}"
            for seed in seeds:
                st = f"{base}_s{seed}"
                pairs["s2_vs_s4_same_seed"].append({"clip": st, **compare(store[("s4", st)], store[("s2", st)], dev)})
            a, b = f"{base}_s{seeds[0]}", f"{base}_s{seeds[1]}"
            pairs["s4_seed_floor"].append({"clip": f"{a} vs {b}", **compare(store[("s4", a)], store[("s4", b)], dev)})
            pairs["s2_seed_pair"].append({"clip": f"{a} vs {b}", **compare(store[("s2", a)], store[("s2", b)], dev)})

    # frame strips: rows s4 seed A, s2 seed A, s4 seed B (the seed floor), 6 frames across the clip
    os.makedirs("results", exist_ok=True)
    strips = []
    T = store[("s4", stem0)][1].shape[1]
    idx = np.linspace(6, T - 1, 6).astype(int).tolist()
    for img in images:
        base = f"{os.path.basename(img)[:-4]}_{os.path.basename(audios[0])[:-4]}"
        rows = [store[("s4", f"{base}_s{seeds[0]}")][1], store[("s2", f"{base}_s{seeds[0]}")][1],
                store[("s4", f"{base}_s{seeds[1]}")][1]]
        H, W = rows[0].shape[2:]
        for kind, scale, crop in (("full", 0.25, None), ("mouth", 0.5, ((H // 2, 7 * H // 8), (W // 4, 3 * W // 4)))):
            name = f"results/strip_{args.tag}_{base}_{kind}.png"
            iio.imwrite(name, strip(rows, idx, scale, crop))
            strips.append(name)

    def mean_of(arm, k):
        return float(np.mean([c[k] for c in clips[arm]]))

    out = {"tag": args.tag, "metadata": metadata(argparse.Namespace(seed=seeds)), "config": vars(args),
           "served_configuration": {"patches": patches, "chunk_patch": args.chunk_patch, "compile": args.compile,
                                    "sage": args.sage, "steps": {k: list(v) for k, v in STEPS.items()},
                                    "resolution_wxh": [clips["s4"][0]["width"], clips["s4"][0]["height"]],
                                    "fps": aura.fps, "frames_per_clip": clips["s4"][0]["frames"],
                                    "chunk_seconds": 4 * aura.cfg.frames_per_block / aura.fps},
           "patches": info, "load_s": load_s, "warmup_s": warm_s,
           "notes": {"sharpness": "mean Laplacian variance of the grey centre crop (proxy, bench/quality_set.py)",
                     "seam_ratio": "mean |frame diff| at chunk boundaries / inside chunks, full frame grey (chunk_test.py)",
                     "jitter_centre": "mean |f[t+1]-2f[t]+f[t-1]| grey centre crop (proxy for flicker, not RAFT WE)",
                     "psnr_ssim": "grey 0..255, per frame then mean; centre = central 50% crop",
                     "wall_ms": "unpaced Aura.generate incl. CPU copy, informational only, not a served latency",
                     "strips": "rows: s4 seed A, s2 seed A, s4 seed B; 6 frames; full at 1/4 scale, mouth crop at 1/2"},
           "clips": clips, "pairs": pairs, "numeric_floor_s4_rerun": numeric, "strips": strips,
           "means": {arm: {k: mean_of(arm, k) for k in ("sharpness", "seam_ratio", "frame_diff_centre", "jitter_centre",
                                                         "wall_ms_per_chunk_p50_unpaced_incl_cpu_copy")}
                     for arm in clips},
           "pair_means": {k: {m: float(np.mean([r[m] for r in v])) for m in
                              ("latent_rel_l1_mean", "psnr_db_mean", "psnr_centre_db_mean", "ssim_mean", "ssim_centre_mean")}
                          for k, v in pairs.items()}}
    path = f"results/quality_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"means": out["means"], "pair_means": out["pair_means"],
                      "numeric": {k: v for k, v in numeric.items() if k != "latent_rel_l1_per_chunk"}}, indent=1))
    print("wrote", path)
    return out


if __name__ == "__main__":
    a = torch.rand(3, 32, 32) * 255
    assert torch.allclose(ssim(a, a), torch.ones(3), atol=1e-4)
    assert float(ssim(a, 255 - a).mean()) < 0.5
    assert float(psnr(a, a).min()) > 90
    u = torch.zeros(3, 9, 8, 8, dtype=torch.uint8)
    assert temporal(u) == (0.0, 0.0)
    out = main()
    n = len(out["config"]["images"].split(",")) * len(out["config"]["audios"].split(",")) * len(out["config"]["seeds"].split(","))
    assert all(len(v) == n for v in out["clips"].values()) and set(out["clips"]) == {"s4", "s2"}
    assert out["served_configuration"]["chunk_seconds"] == 0.5 and out["clips"]["s4"][0]["frames"] == 93
    assert not any(c["nan_or_flat"] for v in out["clips"].values() for c in v), "a clip is flat / NaN"
    floor = np.mean([r["latent_rel_l1_mean"] for r in out["pairs"]["s4_seed_floor"]])
    assert out["numeric_floor_s4_rerun"]["latent_rel_l1_mean"] < floor, "rerun must be closer than a new seed"
    print("ok")
