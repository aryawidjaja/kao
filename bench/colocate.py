"""Phase 5: Moshi (voice) and the AURA face engine running at the same time, each against its own deadline.

Two processes in one container, started together by a file barrier after their own warm-up:
  moshi   kyutai/moshiko-pytorch-bf16 on --moshi-device, paced on the real 80 ms frame clock (the user audio arrives
          live); per frame: mimi encode + lm step + mimi decode GPU time, and whether the frame finished after its
          80 ms deadline (the moshi-rt rule: a frame is late if compute ends after the next frame is due)
  face    bench/engine.py --paced on its 1 s chunk clock (DiT on cuda:0; VAE on cuda:1 in --face-mode 2gpu)
Writes results/colocate_<tag>.json with both sides' late counts, percentiles and telemetry, plus the two raw JSONs.

Usage: python bench/colocate.py --moshi-device cuda:1 --face-mode 2gpu --steps 4 --seconds 24 --tag l40sx2_s4
       python bench/colocate.py --moshi-device cuda:0 --face-mode serial --steps 2 --seconds 24 --tag l40s_s2
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FRAME_MS = 80.0


def moshi_role(args):
    import numpy as np
    import torch
    from moshi.models import LMGen, loaders
    from moshi.run_inference import get_condition_tensors

    from aura_bench import metadata, pct
    from moshi_to_face import SEED, read_wav

    dev = torch.device(args.moshi_device)
    torch.cuda.set_device(dev)
    torch.manual_seed(SEED)
    info = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO)
    mimi = info.get_mimi(device=dev)
    lm = info.get_moshi(device=dev, dtype=torch.bfloat16)
    cond = get_condition_tensors(info.model_type, lm, batch_size=1, cfg_coef=1.0)
    lm_gen = LMGen(lm, cfg_coef=1.0, condition_tensors=cond, **info.lm_gen_config)
    frame_n = int(mimi.sample_rate / mimi.frame_rate)
    user = read_wav(args.user_audio, mimi.sample_rate)
    n_frames = int(args.seconds * mimi.frame_rate)
    audio = np.zeros((n_frames + 40) * frame_n, dtype=np.float32)
    audio[: min(len(user), len(audio))] = user[: len(audio)]
    audio_t = torch.from_numpy(audio).to(dev)[None, None]
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)

    def step(f):
        codes = mimi.encode(audio_t[..., f * frame_n:(f + 1) * frame_n])
        if f == 0:
            mimi.reset_streaming()
        tokens = lm_gen.step(codes[:, :, :1])
        if tokens is not None:
            mimi.decode(tokens[:, 1:])

    with torch.no_grad():
        for f in range(40):  # warm-up (CUDA graphs capture inside moshi on early steps)
            step(f)
        torch.cuda.synchronize()
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        open(os.path.join(args.barrier, "moshi.ready"), "w").close()
        while not os.path.exists(os.path.join(args.barrier, "engine.ready")):
            time.sleep(0.05)
        rows, t0 = [], time.perf_counter()
        for f in range(n_frames):
            due = t0 + f * FRAME_MS / 1e3  # frame f's audio has arrived
            now = time.perf_counter()
            if now < due:
                time.sleep(due - now)
            s = time.perf_counter()
            step(f)
            torch.cuda.synchronize(dev)
            e = time.perf_counter()
            rows.append({"frame": f, "compute_ms": 1e3 * (e - s), "end_after_arrival_ms": 1e3 * (e - due)})
    comp = [r["compute_ms"] for r in rows]
    late = sum(r["end_after_arrival_ms"] > FRAME_MS for r in rows)
    out = {"role": "moshi", "device": str(dev), "metadata": metadata(args), "frames": len(rows),
           "compute_ms": pct(comp), "end_after_arrival_ms": pct([r["end_after_arrival_ms"] for r in rows]),
           "late_frames": int(late), "rule": "late if a frame's compute ends more than 80 ms after its audio arrived"}
    with open(os.path.join(args.barrier, "moshi.json"), "w") as fh:
        json.dump(out, fh)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", default="parent", choices=["parent", "moshi"])
    p.add_argument("--moshi-device", default="cuda:1")
    p.add_argument("--face-mode", default="2gpu", choices=["serial", "2gpu"])
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seconds", type=float, default=24)
    p.add_argument("--user-audio", default="media/clip4.wav")
    p.add_argument("--image", default="media/ref_sample_1.png")
    p.add_argument("--face-audio", default="media/clip1.wav")
    p.add_argument("--patches", default="bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention")
    p.add_argument("--barrier", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--solo", action="store_true", help="run Moshi alone (no face) as the interference baseline")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    if args.role == "moshi":
        return moshi_role(args)

    barrier = tempfile.mkdtemp(prefix="kao_barrier_")
    if args.solo:  # Moshi alone in the same harness: the baseline for the face's interference
        open(os.path.join(barrier, "engine.ready"), "w").close()
        rm = subprocess.call([sys.executable, "bench/colocate.py", "--role", "moshi", "--moshi-device",
                              args.moshi_device, "--seconds", str(args.seconds), "--user-audio", args.user_audio,
                              "--barrier", barrier, "--tag", args.tag])
        moshi = json.load(open(os.path.join(barrier, "moshi.json")))
        out = {"tag": args.tag, "config": vars(args), "exit_codes": {"face": 0, "moshi": rm}, "moshi": moshi,
               "face": None, "metadata": moshi["metadata"]}
        with open(f"results/colocate_{args.tag}.json", "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"{args.tag} (solo): moshi late {moshi['late_frames']}/{moshi['frames']} compute p50 "
              f"{moshi['compute_ms']['p50']:.1f} p99 {moshi['compute_ms']['p99']:.1f} max {moshi['compute_ms']['max']:.1f}")
        return out
    chunks = int(args.seconds)
    face_cmd = [sys.executable, "bench/engine.py", "--image", args.image, "--audio", args.face_audio,
                "--mode", args.face_mode, "--steps", str(args.steps), "--chunks", str(chunks), "--paced",
                "--patches", args.patches, "--compile", "--barrier", barrier, "--tag", f"coloc_{args.tag}"]
    moshi_cmd = [sys.executable, "bench/colocate.py", "--role", "moshi", "--moshi-device", args.moshi_device,
                 "--seconds", str(args.seconds), "--user-audio", args.user_audio, "--barrier", barrier,
                 "--tag", args.tag]
    pf = subprocess.Popen(face_cmd)
    pm = subprocess.Popen(moshi_cmd)
    rf, rm = pf.wait(timeout=1800), pm.wait(timeout=1800)
    face = json.load(open(f"results/engine_coloc_{args.tag}.json"))
    moshi = json.load(open(os.path.join(barrier, "moshi.json")))
    sch = face["schedule"]
    out = {"tag": args.tag, "config": vars(args), "exit_codes": {"face": rf, "moshi": rm},
           "moshi": moshi,
           "face": {"engine_json": f"results/engine_coloc_{args.tag}.json", "summary": face["summary"],
                    "min_startup_buffer_s": sch["min_startup_buffer_s_for_zero_late"],
                    "late_frames_by_buffer": sch["late_frames_by_buffer"], "frames": sch["frames"],
                    "telemetry": face["telemetry"]},
           "metadata": face["metadata"]}
    with open(f"results/colocate_{args.tag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{args.tag}: moshi late {moshi['late_frames']}/{moshi['frames']} compute p50 "
          f"{moshi['compute_ms']['p50']:.1f} p99 {moshi['compute_ms']['p99']:.1f} max {moshi['compute_ms']['max']:.1f} ms"
          f" | face audio->frames p50 {face['summary']['audio_to_frames_s_steady']['p50']:.3f} s, min buffer "
          f"{sch['min_startup_buffer_s_for_zero_late']:.2f} s")
    return out


if __name__ == "__main__":
    out = main()
    if isinstance(out, dict) and out.get("role") != "moshi":
        assert out["exit_codes"] == {"face": 0, "moshi": 0}, out["exit_codes"]
        assert out["moshi"]["frames"] == int(out["config"]["seconds"] * 12.5)
    print("ok")
