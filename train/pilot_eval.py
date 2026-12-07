"""Pilot 1 generation eval at the served resolution (576x576 portraits), AURA's released pipeline unchanged.

Configurations (same inputs, seed, 4 denoising steps, eager):
  released_4   AURA-1.3B as released (stage2_dmd), 4-latent chunks (1.0 s)
  released_1   same weights, inference-only 1-latent chunks (fpb1w4, 0.25 s): known to degrade (chunk_test_v1)
  stage1_4     released Stage 1 checkpoint (the init of both arms), 4-latent chunks
  stage1_1     released Stage 1 checkpoint, fpb1w4
  control_4    Stage 1 + the control arm's trained LoRA, 4-latent chunks
  student_1    Stage 1 + the student arm's trained LoRA, fpb1w4
Per clip: seam ratio (frame difference at chunk boundaries / inside chunks; full frame and a lower-centre crop where
these portraits' mouths are, a fixed-box proxy), sharpness proxy (Laplacian variance of the grey centre crop,
bench/quality_set.py), mean inside-chunk motion, and DiT GPU time per chunk (CUDA events around every model call).
Clips go to /work/pilot1/eval/<config>__<image>_<audio>.mp4 for SyncNet (bench/syncnet_eval.py on kao-metrics).
--timing: afterwards, torch.compile'd blocks + bf16 Linears, fpb1w4, 20 chunks at 4 and 2 steps: DiT ms per chunk.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
sys.path.insert(0, HERE)

from aura_bench import metadata, pct, preencode_t5, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402
from chunk_test import boundary_ratio  # noqa: E402
from pilot_stage1 import RUNS, STAGE1, merge_into  # noqa: E402
from quality_set import sharpness  # noqa: E402

STAGE2 = "stage2_dmd/step-6500_ema_merged.safetensors"
CONFIGS = [  # name, checkpoint, trained run tag, chunk patch
    ("released_4", STAGE2, None, None),
    ("released_1", STAGE2, None, "fpb1w4"),
    ("stage1_4", STAGE1, None, None),
    ("stage1_1", STAGE1, None, "fpb1w4"),
    ("control_4", STAGE1, "control", None),
    ("student_1", STAGE1, "student", "fpb1w4"),
]


def load_state(name):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sd = load_file(hf_hub_download("kyutai/AURA-1.3B", name, revision=os.environ.get("KAO_AURA_HF_REV")))
    sd = {k: v for k, v in sd.items() if not k.startswith("frame_packer.")}
    sd["trainable_cond_mask.weight"] = sd["trainable_cond_mask.weight"][:2]
    return sd


def set_weights(aura, sd, run_tag):
    """Fresh fp32 weights, then the run's LoRA merged in fp32, then bf16 Linears (bench patch bf16_linear)."""
    from safetensors.torch import load_file

    aura.model.load_state_dict({k: v.cuda() for k, v in sd.items()}, assign=True)
    aura.model.requires_grad_(False)
    info = {}
    if run_tag:
        tr = load_file(f"{RUNS}/{run_tag}/trainable.safetensors")
        info["merged_linears"] = merge_into(aura.model, tr)
        info["trained_state"] = f"{RUNS}/{run_tag}/trainable.safetensors"
    info["patches"] = apply_patches(aura, ["bf16_linear"])
    return info


def mouth_crop(u8):
    """Lower-centre box (rows 55-85 %, cols 30-70 %): where the mouth sits in these centred portraits (proxy)."""
    _, _, h, w = u8.shape
    return u8[:, :, int(0.55 * h):int(0.85 * h), int(0.30 * w):int(0.70 * w)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="media/ref_sample_3.png,media/ref_sample_2.png")
    p.add_argument("--audios", default="media/clip1.wav,media/clip4.wav")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--configs", default=",".join(c[0] for c in CONFIGS))
    p.add_argument("--out", default="/work/pilot1/eval")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--tag", default="v1")
    args = p.parse_args()

    from aura import Aura
    from aura import pipeline as aura_pipeline

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b")
    base_cfg = (aura.cfg.frames_per_block, aura.cfg.kv_window)
    calls = []
    orig_forward = aura.model.forward

    def timed_forward(*a, **k):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        o = orig_forward(*a, **k)
        e.record()
        calls.append((s, e))
        return o

    aura.model.forward = timed_forward
    out = {"what": "pilot1 generation eval", "metadata": metadata(args), "config": vars(args),
           "resolution": "576x576 (square portraits -> AURA bucket 1.00), 16 fps, 4 steps, eager, bf16 Linears",
           "sharpness_note": "Laplacian variance of grey centre crop (proxy, bench/quality_set.py)",
           "configs": {}}
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    wanted = args.configs.split(",")
    sd_cache = {}
    for name, ckpt, run_tag, patch in CONFIGS:
        if name not in wanted:
            continue
        if ckpt not in sd_cache:
            sd_cache.clear()
            sd_cache[ckpt] = load_state(ckpt)
        aura.model.forward = orig_forward
        info = set_weights(aura, sd_cache[ckpt], run_tag)
        orig_forward = aura.model.forward
        aura.model.forward = timed_forward
        aura.cfg.frames_per_block, aura.cfg.kv_window = base_cfg
        if patch:
            info["chunk"] = apply_patches(aura, [patch])
        fpb = aura.cfg.frames_per_block
        steps = len(aura.cfg.denoising_steps)
        chunk_frames = 4 * fpb
        n_chunks = int(np.ceil(args.seconds * aura.fps / chunk_frames))
        rows = []
        for img in args.images.split(","):
            for aud in args.audios.split(","):
                calls.clear()
                chunks = list(aura.generate(img, aud, num_chunks=n_chunks, seed=args.seed))
                torch.cuda.synchronize()
                per_call = [s.elapsed_time(e) for s, e in calls]
                per_chunk = [sum(per_call[i:i + steps]) for i in range(0, len(per_call), steps)]
                u8 = torch.cat([((c.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for c in chunks], dim=1)
                ratio, b, inside = boundary_ratio(u8, chunk_frames - 3, chunk_frames)
                mratio, mb, minside = boundary_ratio(mouth_crop(u8), chunk_frames - 3, chunk_frames)
                stem = f"{os.path.basename(img)[:-4]}_{os.path.basename(aud)[:-4]}"
                path = f"{args.out}/{name}__{stem}.mp4"
                save_clip(path, chunks, aura.fps, aud, 60)
                if stem == "ref_sample_3_clip1":
                    idx = np.linspace(8, u8.shape[1] - 1, 6).astype(int)
                    strip = torch.cat([u8[:, i] for i in idx], dim=2)
                    strip = torch.nn.functional.interpolate(strip[None].float(), scale_factor=0.5)[0].byte()
                    import imageio.v3 as iio

                    iio.imwrite(f"figures/pilot_stage1_strip_{name}.png", strip.permute(1, 2, 0).numpy())
                n = u8.shape[1]
                sec = aura.fps
                rows.append({"clip": stem, "path": path, "frames": int(n), "resolution": [int(u8.shape[3]), int(u8.shape[2])],
                             "seam_ratio": ratio, "boundary_jump": b, "inside_jump": inside,
                             "seam_ratio_mouth": mratio, "inside_jump_mouth": minside,
                             "sharpness": sharpness(u8), "sharpness_first_s": sharpness(u8[:, :sec]),
                             "sharpness_last_s": sharpness(u8[:, -sec:]),
                             "dit_ms_per_chunk": per_chunk, "dit_ms_total": float(sum(per_call))})
        keys = ("seam_ratio", "seam_ratio_mouth", "sharpness", "sharpness_first_s", "sharpness_last_s", "inside_jump",
                "inside_jump_mouth")
        steady = [x for r in rows for x in r["dit_ms_per_chunk"][3:]]  # chunks 0-2 fill the cache
        out["configs"][name] = {"checkpoint": ckpt, "run": run_tag, "info": info, "latent_frames_per_chunk": fpb,
                                "kv_window": aura.cfg.kv_window, "chunk_seconds": chunk_frames / aura.fps,
                                "clips": rows, "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
                                "dit_ms_per_chunk_eager_steady": pct(steady)}
        m = out["configs"][name]["mean"]
        print(f"{name:11s} seam {m['seam_ratio']:.2f} mouth-seam {m['seam_ratio_mouth']:.2f} sharp {m['sharpness']:.1f} "
              f"(first s {m['sharpness_first_s']:.1f}, last s {m['sharpness_last_s']:.1f}) DiT/chunk p50 "
              f"{out['configs'][name]['dit_ms_per_chunk_eager_steady']['p50']:.0f} ms", flush=True)
        with open(f"results/pilot_stage1_eval_{args.tag}.json", "w") as f:
            json.dump(out, f, indent=1)

    if args.timing:
        aura.model.forward = orig_forward
        aura.cfg.frames_per_block, aura.cfg.kv_window = base_cfg
        apply_patches(aura, ["fpb1w4"])
        for i, blk in enumerate(aura.model.blocks):
            aura.model.blocks[i] = torch.compile(blk, dynamic=True)
        orig_forward = aura.model.forward
        aura.model.forward = timed_forward
        img, aud = args.images.split(",")[0], args.audios.split(",")[0]
        tim = {}
        for steps_patch in ([], ["steps2"]):
            if steps_patch:
                apply_patches(aura, steps_patch)
            steps = len(aura.cfg.denoising_steps)
            list(aura.generate(img, aud, num_chunks=8, seed=args.seed))  # warm-up: compile + cache fill shapes
            calls.clear()
            t0 = time.perf_counter()
            list(aura.generate(img, aud, num_chunks=20, seed=args.seed))
            wall = time.perf_counter() - t0
            torch.cuda.synchronize()
            per_call = [s.elapsed_time(e) for s, e in calls]
            per_chunk = [sum(per_call[i:i + steps]) for i in range(0, len(per_call), steps)]
            tim[f"steps{steps}"] = {"dit_ms_per_chunk_all": pct(per_chunk), "dit_ms_per_chunk_steady": pct(per_chunk[4:]),
                                    "per_chunk": per_chunk, "wall_s_20_chunks_incl_vae": wall,
                                    "chunk_deadline_ms": 250.0}
            print(f"compiled fpb1w4 {steps} steps: DiT/chunk steady p50 {tim[f'steps{steps}']['dit_ms_per_chunk_steady']['p50']:.1f}"
                  f" p99 {tim[f'steps{steps}']['dit_ms_per_chunk_steady']['p99']:.1f} ms", flush=True)
        out["timing_compiled_fpb1w4"] = {"what": "torch.compile per block (dynamic), bf16 Linears, SDPA (no Sage), "
                                                 "released weights (speed does not depend on the weights), 576x576, "
                                                 "warm-up 8 chunks then 20 timed; steady = chunks 4+",
                                         **tim}
        with open(f"results/pilot_stage1_eval_{args.tag}.json", "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    u = torch.zeros(3, 4, 100, 100, dtype=torch.uint8)
    assert mouth_crop(u).shape == (3, 4, 30, 40)
    out = main()
    for c in out["configs"].values():
        assert len(c["clips"]) > 0 and all(r["frames"] > 0 for r in c["clips"])
    print("ok")
