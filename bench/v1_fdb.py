"""V1: Full-Duplex-Bench v1.0 (arXiv 2503.04721) through kao's Moshi (stock kyutai/moshiko-pytorch-bf16, the LMGen
sampling defaults of the checkpoint, as app/server.py and bench/live_duplex.py use it), offline on Moshi's 80 ms clock.

The benchmark's own client (v1_v1.5/model_inference/moshi/inference.py) streams input.wav at 24 kHz in 1,920-sample
frames to a Moshi server in real time and writes the PCM it gets back, starting one frame in. Here the same frames go
straight into Mimi + LMGen in one process: the output of step f is written at f x 80 ms (zeros while LMGen returns
None), which is the same placement without network or scheduling jitter. Several samples run as one batch (each row
of the batch is an independent stream; padding past a sample's end is cut off). Output: <out>/<task>/<id>/output.wav
(24 kHz, 16-bit, as long as input.wav), next to copies of the task's annotation files, so FDB's asr.py and
evaluation scripts run on it unmodified.

Variants:
  fdb     input.wav as is (the FDB paper's harness).
  sil3    3 s of silence before input.wav, the first 3 s of output dropped (Kyutai's harness note, arXiv 2606.11167:
          prepends silence so Moshi's opening greeting is not counted; exact Kyutai code not seen: approximation).

    python bench/v1_fdb.py --data /work/v1/data/v1_0 --tasks synthetic_pause_handling,icc_backchannel,synthetic_user_interruption \
        --variant fdb --batch 8 --out /work/v1/out/fdb
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED = 42


def read24(path):
    """FDB's client resamples with torchaudio; that image has no torchaudio, so a polyphase (Kaiser) resampler is used:
    scipy.signal.resample_poly if present, else julius (a moshi dependency). Same rate, slightly different filter."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 24000:
        try:
            from math import gcd

            from scipy.signal import resample_poly
            g = gcd(sr, 24000)
            x = resample_poly(x, 24000 // g, sr // g)
        except ImportError:
            import julius
            import torch
            x = julius.resample_frac(torch.from_numpy(x), sr, 24000).numpy()
    return x.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--variant", choices=["fdb", "sil3"], default="fdb")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    import soundfile as sf
    import torch
    from moshi.models import LMGen, loaders
    from moshi.run_inference import get_condition_tensors

    dev = torch.device("cuda")
    info = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO)
    mimi = info.get_mimi(device=dev)
    lm = info.get_moshi(device=dev, dtype=torch.bfloat16)
    frame_n = int(mimi.sample_rate / mimi.frame_rate)
    pre = int(3 * mimi.sample_rate) if a.variant == "sil3" else 0
    summary = {"variant": a.variant, "batch": a.batch, "lm_gen_config": info.lm_gen_config, "repo": loaders.DEFAULT_REPO,
               "seed": SEED, "tasks": {}}
    for task in a.tasks.split(","):
        dirs = sorted(d for d in glob.glob(f"{a.data}/{task}/*") if os.path.exists(f"{d}/input.wav"))
        if a.limit:
            dirs = dirs[: a.limit]
        items = [(d, read24(f"{d}/input.wav")) for d in dirs]
        items.sort(key=lambda x: len(x[1]))  # similar lengths per batch: less padding
        step_ms, t_task = [], time.time()
        for b0 in range(0, len(items), a.batch):
            batch = items[b0:b0 + a.batch]
            B = len(batch)
            n = max(len(x) for _, x in batch) + pre
            n_frames = -(-n // frame_n)
            audio = np.zeros((B, n_frames * frame_n), np.float32)
            for i, (_, x) in enumerate(batch):
                audio[i, pre:pre + len(x)] = x
            cond = get_condition_tensors(info.model_type, lm, batch_size=B, cfg_coef=1.0)
            lm_gen = LMGen(lm, cfg_coef=1.0, condition_tensors=cond, **info.lm_gen_config)
            out = np.zeros((B, n_frames * frame_n), np.float32)
            at = torch.from_numpy(audio).to(dev)[:, None]
            torch.manual_seed(SEED)
            with torch.no_grad(), mimi.streaming(B), lm_gen.streaming(B):
                for f in range(n_frames):
                    t = time.perf_counter()
                    codes = mimi.encode(at[..., f * frame_n:(f + 1) * frame_n])
                    tokens = lm_gen.step(codes)
                    if tokens is not None:
                        out[:, f * frame_n:(f + 1) * frame_n] = mimi.decode(tokens[:, 1:])[:, 0].float().cpu().numpy()
                    else:
                        torch.cuda.synchronize()
                    step_ms.append(1e3 * (time.perf_counter() - t))
            for i, (d, x) in enumerate(batch):
                o = out[i, pre:pre + len(x)]
                dst = f"{a.out}/{task}/{os.path.basename(d)}"
                os.makedirs(dst, exist_ok=True)
                for f_ in glob.glob(f"{d}/*"):
                    if os.path.isfile(f_) and not f_.endswith("output.wav") and not f_.endswith("output.json"):
                        shutil.copy(f_, dst)
                sf.write(f"{dst}/output.wav", np.clip(o, -1, 1), 24000, subtype="PCM_16")
            print(task, f"{b0 + B}/{len(items)}", f"step p50 {np.median(step_ms):.1f} ms", flush=True)
        dur = [len(x) / 24000 for _, x in items]
        summary["tasks"][task] = {"samples": len(items), "audio_s_total": float(sum(dur)),
                                  "audio_s_median": float(np.median(dur)) if dur else None,
                                  "step_ms_p50": float(np.median(step_ms)) if step_ms else None,
                                  "step_ms_p99": float(np.percentile(step_ms, 99)) if step_ms else None,
                                  "wall_s": time.time() - t_task}
    from aura_bench import metadata
    summary["metadata"] = metadata(argparse.Namespace(seed=SEED))
    os.makedirs("results", exist_ok=True)
    json.dump(summary, open(f"results/v1_infer_{a.variant}.json", "w"), indent=1)
    return summary


if __name__ == "__main__":
    s = main()
    assert all(t["samples"] > 0 for t in s["tasks"].values()), s["tasks"]
    print("ok")
