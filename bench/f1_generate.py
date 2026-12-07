"""F1 generation: AURA-1.3B on kao-val-100 (bench/modal_f1.py builds /work/f1/manifest.json) for one config.

Every clip: reference = Hallo3 frame 0 as-is, audio = the AURA-Dataset 10 s WAV, AURA's default prompt, torch.compile,
patches bf16_linear,vae_fuse_norm_silu,vae_channels_last, then the config's chunk patch / steps / seed. 157 frames
(9.81 s at 16 fps) for both chunk sizes: 1 s chunks = 13 + 9 x 16, 0.5 s chunks = 5 + 19 x 8.
Clips go to --out/<id>.mp4 with the driving audio (H.264, as bench/aura_bench.save_clip); a sidecar <id>.json marks a
finished clip, so a rerun resumes. Summary: results/f1_gen_<config>.json.

    python bench/f1_generate.py --config b --chunk-patch fpb2w2 --steps 2 --seed 42 --n 100 --out /work/f1/gen/b
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402
from quality_set import sharpness  # noqa: E402

PATCHES = "bf16_linear,vae_fuse_norm_silu,vae_channels_last"
FRAMES = 157


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--chunk-patch", default="")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--manifest", default="/work/f1/manifest.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from engine import build

    man = json.load(open(a.manifest))["ids"][: a.n]
    t0 = time.perf_counter()
    aura, info = build(argparse.Namespace(patches=PATCHES, compile=True, steps=a.steps))
    if a.chunk_patch:
        info.update(apply_patches(aura, [a.chunk_patch]))
    fpc = 4 * aura.cfg.frames_per_block
    chunks = 1 + (FRAMES - (fpc - 3)) // fpc
    assert (fpc - 3) + (chunks - 1) * fpc == FRAMES, (fpc, chunks)
    load_s = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    t1 = time.perf_counter()
    list(aura.generate(man[0]["ref"], man[0]["audio"], num_chunks=3, seed=7))  # compile warm-up, not kept
    warm_s = time.perf_counter() - t1
    rows = []
    for m in man:
        side = f"{a.out}/{m['id']}.json"
        if os.path.exists(side):
            rows.append(json.load(open(side)))
            continue
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = list(aura.generate(m["ref"], m["audio"], num_chunks=chunks, seed=a.seed))
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t
        u8 = torch.cat([((c.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for c in out], dim=1)
        path = f"{a.out}/{m['id']}.mp4"
        save_clip(path, out, aura.fps, m["audio"], 10)
        r = {"id": m["id"], "path": path, "frames": int(u8.shape[1]), "width": int(u8.shape[3]),
             "height": int(u8.shape[2]), "gen_s": gen_s, "sharpness_proxy": sharpness(u8),
             "flat_or_nan": bool(u8.float().std() < 5.0)}
        json.dump(r, open(side, "w"))
        rows.append(r)
        print(a.config, len(rows), m["id"], f"{gen_s:.1f} s", r["width"], "x", r["height"], flush=True)
    res = {"config": a.config, "args": vars(a), "patches": PATCHES, "patch_info": info, "chunks": chunks,
           "frames_per_chunk": fpc, "fps": aura.fps, "steps": list(aura.cfg.denoising_steps), "load_s": load_s,
           "warmup_s": warm_s, "complete": len(rows) == len(man), "clips": rows,
           "gen_s_per_clip_median": float(np.median([r["gen_s"] for r in rows])),
           "prompt": "AURA default prompt for every id (deviation from the dataset recipe, see bench/modal_f1.py)",
           "metadata": metadata(argparse.Namespace(seed=a.seed))}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/f1_gen_{a.config}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    res = main()
    assert res["complete"], "not all clips generated"
    assert all(r["frames"] == FRAMES for r in res["clips"]), {r["frames"] for r in res["clips"]}
    assert not any(r["flat_or_nan"] for r in res["clips"]), "a clip is flat / NaN"
    print("ok")
