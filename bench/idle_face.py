"""Phase 6: what AURA-1.3B's face does while the agent is silent (AURA has no listening input).

Drives AURA with speech / silence / speech (--seg seconds each, LibriSpeech speech) and measures, per video frame:
  mouth_motion  mean |frame_t - frame_{t-1}| over a lower-centre box (rows 55-85%, cols 30-70% of the frame), where the
                mouth sits in these 576x576 portraits (proxy, no landmark detector)
  frame_motion  the same over the whole frame (head and background motion proxy)
and compares the silent segment with the speech segments (first 0.5 s after each boundary excluded: a chunk spans 1 s).
Writes results/idle_face_<tag>.json and a short mp4 to media/generated/.

Usage: python bench/idle_face.py --image media/ref_sample_1.png --speech media/clip1.wav --tag l40s
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, pct, preencode_t5, save_clip  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--speech", required=True)
    p.add_argument("--seg", type=float, default=4.0)
    p.add_argument("--seeds", default="42,1042")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    import librosa
    import soundfile as sf
    from aura import Aura
    from aura import pipeline as aura_pipeline

    sr = 24000
    speech, _ = librosa.load(args.speech, sr=sr, mono=True)
    n = int(args.seg * sr)
    audio = np.concatenate([speech[:n], np.zeros(n, np.float32), speech[n:2 * n]])
    wav = "/tmp/idle_test.wav"
    sf.write(wav, audio, sr, subtype="PCM_16")

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b")
    apply_patches(aura, ["bf16_linear"])  # bit-identical to released
    fps = aura.fps
    chunks = int(np.ceil(3 * args.seg))
    out = {"tag": args.tag, "metadata": metadata(argparse.Namespace(seed=args.seeds)), "config": vars(args), "seeds": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        frames = list(aura.generate(args.image, wav, num_chunks=chunks, seed=seed))
        v = torch.cat([((f.clamp(-1, 1) + 1) * 127.5) for f in frames], dim=1).float().mean(dim=0)  # [T, H, W] grey
        t, h, w = v.shape
        d = (v[1:] - v[:-1]).abs()
        mouth = d[:, int(0.55 * h):int(0.85 * h), int(0.30 * w):int(0.70 * w)].mean(dim=(1, 2)).numpy()
        whole = d.mean(dim=(1, 2)).numpy()
        times = (np.arange(1, t)) / fps
        seg = args.seg

        def sel(a, lo, hi):
            m = (times >= lo + 0.5) & (times < hi)
            return a[m].tolist()

        res = {"frames": int(t)}
        for name, arr in (("mouth_motion", mouth), ("frame_motion", whole)):
            sp = sel(arr, 0, seg) + sel(arr, 2 * seg, min(3 * seg, times[-1] + 1e-6))
            si = sel(arr, seg, 2 * seg)
            res[name] = {"speech": pct(sp), "silence": pct(si),
                         "silence_over_speech_mean": float(np.mean(si) / np.mean(sp))}
        res["mouth_motion_series"] = [round(float(x), 3) for x in mouth]
        out["seeds"][str(seed)] = res
        if seed == int(args.seeds.split(",")[0]):
            os.makedirs("media/generated", exist_ok=True)
            out["clip"] = f"media/generated/idle_face_{args.tag}.mp4"
            save_clip(out["clip"], frames, fps, wav, 3 * seg)
        print(seed, {k: round(res[k]["silence_over_speech_mean"], 3) for k in ("mouth_motion", "frame_motion")},
              "mouth speech/silence mean", round(res["mouth_motion"]["speech"]["mean"], 2),
              round(res["mouth_motion"]["silence"]["mean"], 2))
    with open(f"results/idle_face_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    out = main()
    for r in out["seeds"].values():
        assert r["mouth_motion"]["speech"]["n"] > 10 and r["mouth_motion"]["silence"]["n"] > 10
    print("ok")
