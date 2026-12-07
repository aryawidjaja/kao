"""Instrumented AURA-1.3B streaming benchmark. Runs inside the Modal GPU container (see bench/modal_app.py).

It drives the released `aura.Aura.generate` generator unchanged and only wraps its stages with CUDA-event timers
(no AURA code is copied; AURA is Snap Inc. Non-Commercial licensed). Per run it records:
- per chunk: wall time when the chunk was requested and when it was ready (after AURA's own synchronize + .cpu())
- per stage GPU time (CUDA events): Mimi features, T5, reference VAE encode, audio tokens, each DiT step,
  KV-cache advance, VAE decode
- the presentation schedule: frame i is due at ready(chunk 0) + B + i/fps; late frames for several startup buffers B,
  and the smallest B with zero late frames
- simulated live pacing (audio of chunk r complete at (r+1) * chunk_s): per-chunk audio-to-ready latency
- GPU telemetry (nvidia-smi every 100 ms), peak memory, full metadata

Usage (on the GPU box):
  python bench/aura_bench.py --image media/ref_sample_1.png --audio media/clip1.wav --chunks 20 --tag l4_eager
Options: --compile, --t5 gpu|freed, --warmup-chunks N, --save-video SECONDS
"""

import argparse
import importlib.metadata as md
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

BUFFERS_S = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


class Telemetry:
    """nvidia-smi sampled every 100 ms in a background thread, stamped with perf_counter."""

    FIELDS = "power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used"

    def __init__(self):
        self.rows, self.proc = [], None

    def start(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                vals = [float(x) for x in line.strip().split(",")]
            except ValueError:
                continue
            self.rows.append([time.perf_counter(), *vals])

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=5)

    def summary(self, t0, t1):
        rows = np.array([r for r in self.rows if t0 <= r[0] <= t1]) if self.rows else np.zeros((0, 7))
        names = ["power_w", "sm_clock_mhz", "mem_clock_mhz", "temp_c", "util_pct", "mem_used_mib"]
        if len(rows) == 0:
            return {"samples": 0}
        out = {"samples": int(len(rows))}
        for i, n in enumerate(names, start=1):
            col = rows[:, i]
            out[n] = {"min": float(col.min()), "p50": float(np.median(col)), "max": float(col.max())}
        return out


class StageTimer:
    """Wraps callables so each call records a pair of CUDA events, tagged with the current chunk index."""

    def __init__(self):
        self.chunk = -1
        self.events = []  # (name, chunk, step_in_chunk, start_event, end_event)
        self.step = 0

    def wrap(self, fn, name):
        def wrapped(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            step = self.step if name == "dit_step" else 0
            if name == "dit_step":
                self.step += 1
            self.events.append((name, self.chunk, step, start, end))
            return out

        return wrapped

    def new_chunk(self, r):
        self.chunk, self.step = r, 0

    def resolve(self):
        torch.cuda.synchronize()
        return [{"stage": n, "chunk": c, "step": s, "gpu_ms": a.elapsed_time(b)} for n, c, s, a, b in self.events]


def pct(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return None
    return {"n": int(len(xs)), "p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)),
            "p99": float(np.percentile(xs, 99)), "max": float(xs.max()), "min": float(xs.min()),
            "mean": float(xs.mean())}


def schedule(chunks, fps):
    """Presentation schedule from chunk ready times (s, relative to the timed run start).
    Frame i (global) is due at ready[0] + B + i / fps; it is late if its chunk was ready after that."""
    frame_ready = []
    for c in chunks:
        frame_ready += [c["ready_s"]] * c["frames"]
    frame_ready = np.array(frame_ready)
    idx = np.arange(len(frame_ready))
    slack_needed = frame_ready - frame_ready[0] - idx / fps  # B needed for each frame
    out = {"frames": int(len(frame_ready)), "min_startup_buffer_s_for_zero_late": float(max(0.0, slack_needed.max())),
           "late_frames_by_buffer": {}}
    for b in BUFFERS_S:
        late = int((slack_needed > b + 1e-9).sum())
        out["late_frames_by_buffer"][f"{b:g}"] = late
    return out


def simulate_live(chunk_compute_s, chunk_s):
    """Audio for chunk r is complete at (r+1)*chunk_s; chunk r starts when its audio is complete and the GPU is free.
    Returns per-chunk latency (ready - audio complete). Assumes compute does not depend on idle gaps (stated)."""
    ready, lat = 0.0, []
    for r, c in enumerate(chunk_compute_s):
        audio_done = (r + 1) * chunk_s
        ready = max(audio_done, ready) + c
        lat.append(ready - audio_done)
    return lat


def metadata(args):
    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    try:
        aura_url = json.loads(md.distribution("aura").read_text("direct_url.json") or "{}")
    except Exception:
        aura_url = {}
    return {
        "machine": os.environ.get("KAO_MACHINE", "unknown"),
        "gpu": torch.cuda.get_device_name(0),
        "nvidia_smi": smi,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "packages": {p: ver(p) for p in ["aura", "moshi", "torchvision", "transformers", "numpy"]},
        "aura_commit": os.environ.get("KAO_AURA_COMMIT"),
        "aura_install": aura_url,
        "kao_git": os.environ.get("KAO_GIT", "unknown"),
        "command": " ".join([sys.executable.split("/")[-1]] + sys.argv),
        "python": sys.version.split()[0],
        "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "seed": args.seed,
    }


def preencode_t5(aura_pipeline):
    """Replace aura.pipeline.T5EncoderModel (constructed first in Aura.__init__, pipeline.py:48-54) with a stand-in
    that loads the real umT5 on the GPU, encodes DEFAULT_PROMPT exactly as generate() would, frees the model and
    returns the cached embedding on every call. Peak load memory becomes max(umT5, rest) instead of their sum."""
    real_cls = aura_pipeline.T5EncoderModel

    class PreencodedT5:
        def __init__(self, **kwargs):
            # The vendored loader builds umT5 in float32 inside `with torch.device(device)` and casts afterwards
            # (aura/wan/t5.py:442-446): ~22.7 GB transient on the GPU, more than a 24 GB L4 has. Build it on the CPU
            # instead, then move the bf16 weights to the GPU to encode: same weights, same GPU computation.
            device = kwargs["device"]
            model = real_cls(**{**kwargs, "device": "cpu"})
            model.model.to(device)
            model.device = device
            with torch.no_grad():
                self.ctx = model([aura_pipeline.DEFAULT_PROMPT], device)
            del model
            torch.cuda.empty_cache()

        def __call__(self, texts, device):
            assert list(texts) == [aura_pipeline.DEFAULT_PROMPT], "preencode only supports the default prompt"
            return self.ctx

    aura_pipeline.T5EncoderModel = PreencodedT5


def run_once(aura, timer, args, num_chunks, keep_video=0.0):
    """One pass of aura.generate; returns per-chunk records and (optionally) the first seconds of frames."""
    timer.events.clear()
    gen = aura.generate(args.image, args.audio, num_chunks=num_chunks, seed=args.seed)
    chunks, frames, t_start = [], [], time.perf_counter()
    r = 0
    while True:
        timer.new_chunk(r)
        t_req = time.perf_counter()
        try:
            video = next(gen)
        except StopIteration:
            break
        t_ready = time.perf_counter()
        chunks.append({"chunk": r, "request_s": t_req - t_start, "ready_s": t_ready - t_start,
                       "wall_ms": 1e3 * (t_ready - t_req), "frames": int(video.shape[1])})
        if keep_video and sum(f.shape[1] for f in frames) < keep_video * aura.fps:
            frames.append(video)
        r += 1
    return chunks, frames, t_start, timer.resolve()


def save_clip(path, frames, fps, audio, seconds):
    import imageio
    import imageio_ffmpeg

    video = torch.cat(frames, dim=1)[:, : int(seconds * fps)]
    arr = ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
    tmp = path + ".noaudio.mp4"
    with imageio.get_writer(tmp, fps=fps, codec="libx264", quality=7, macro_block_size=1) as w:
        for f in arr:
            w.append_data(f)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", path], check=True)
    os.remove(tmp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--warmup-chunks", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--t5", choices=["gpu", "freed", "preencode"], default="gpu",
                   help="gpu: as released (umT5 stays on the GPU). freed: encode the prompt once on the GPU after "
                        "loading, then drop umT5. preencode: load umT5 alone first, encode the default prompt on the "
                        "GPU, free it, then load the rest (fits a 24 GB L4). All three give the same prompt embedding; "
                        "memory-only changes outside the timed loop")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", required=True)
    p.add_argument("--save-video", type=float, default=0.0, help="seconds of the timed run to save as mp4")
    p.add_argument("--patches", default="", help="comma list from bench/aura_patches.py, applied after loading")
    args = p.parse_args()

    from aura import Aura
    from aura import kv_cache as aura_kv
    from aura import pipeline as aura_pipeline

    meta = metadata(args)
    result = {"tag": args.tag, "metadata": meta, "config": vars(args), "status": "started"}
    out_path = f"results/aura_{args.tag}.json"
    tel = Telemetry()
    tel.start()
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if args.t5 == "preencode":
            preencode_t5(aura_pipeline)
        aura = Aura("aura-1.3b", compile=args.compile)
        result["load_s"] = time.perf_counter() - t0
        result["memory_after_load_gib"] = torch.cuda.memory_allocated() / 2**30

        if args.t5 == "freed":
            with torch.no_grad():  # generate() is @torch.no_grad and calls T5 outside autocast (pipeline.py:103,120)
                ctx = aura.text_encoder([aura_pipeline.DEFAULT_PROMPT], aura.device)
            del aura.text_encoder
            torch.cuda.empty_cache()
            aura.text_encoder = lambda texts, device: ctx
            result["memory_after_t5_freed_gib"] = torch.cuda.memory_allocated() / 2**30

        import hashlib

        with torch.no_grad():  # fingerprint of the prompt embedding, to show the T5 modes are bit-identical
            emb = aura.text_encoder([aura_pipeline.DEFAULT_PROMPT], aura.device)[0]
        result["prompt_embedding"] = {"shape": list(emb.shape), "dtype": str(emb.dtype),
                                      "sha256": hashlib.sha256(emb.float().cpu().numpy().tobytes()).hexdigest()}

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from aura_patches import apply as apply_patches

        result["patches"] = apply_patches(aura, [x.strip() for x in args.patches.split(",")])
        result["memory_after_patches_gib"] = torch.cuda.memory_allocated() / 2**30

        timer = StageTimer()
        aura.audio_features = timer.wrap(aura.audio_features, "mimi_features")
        aura.text_encoder = timer.wrap(aura.text_encoder, "t5_prompt")
        aura.vae.encode = timer.wrap(aura.vae.encode, "ref_vae_encode")
        aura.model.encode_audio = timer.wrap(aura.model.encode_audio, "audio_tokens")
        aura.model.forward = timer.wrap(aura.model.forward, "dit_step")
        aura.decode = timer.wrap(aura.decode, "vae_decode")
        aura_kv.KVCache.advance = timer.wrap(aura_kv.KVCache.advance, "kv_advance")

        # Resolution actually used (the portrait picks the bucket).
        ref = aura.load_image(args.image)
        _, _, _, h, w = ref.shape
        result["resolution"] = {"width": int(w), "height": int(h)}
        result["fps"] = aura.fps
        cfg = aura.cfg
        result["model_config"] = {"steps": list(cfg.denoising_steps), "latent_frames_per_chunk": cfg.frames_per_block,
                                  "video_frames_per_chunk": cfg.vae_stride[0] * cfg.frames_per_block,
                                  "kv_window": cfg.kv_window}

        # Warm-up pass (also triggers torch.compile), then the timed pass.
        tw = time.perf_counter()
        warm, _, _, _ = run_once(aura, timer, args, args.warmup_chunks)
        result["warmup"] = {"chunks": len(warm), "wall_s": time.perf_counter() - tw,
                            "chunk_wall_ms": [c["wall_ms"] for c in warm]}

        torch.cuda.reset_peak_memory_stats()
        chunks, frames, t_start, stages = run_once(aura, timer, args, args.chunks, keep_video=args.save_video)
        t_end = time.perf_counter()
        result["peak_memory_gib"] = {"allocated": torch.cuda.max_memory_allocated() / 2**30,
                                     "reserved": torch.cuda.max_memory_reserved() / 2**30}
        result["chunks"] = chunks
        result["stages_raw"] = stages

        chunk_s = result["model_config"]["video_frames_per_chunk"] / aura.fps
        steady = [c for c in chunks if c["chunk"] >= 3]  # cache full from chunk 2 on; skip one more for safety
        intervals = [b["ready_s"] - a["ready_s"] for a, b in zip(chunks, chunks[1:])]
        result["summary"] = {
            "chunk_seconds_of_video": chunk_s,
            "time_to_first_chunk_s": chunks[0]["ready_s"],
            "chunk_wall_ms_all": pct([c["wall_ms"] for c in chunks]),
            "chunk_wall_ms_steady": pct([c["wall_ms"] for c in steady]),
            "chunk_interval_ms": pct([1e3 * x for x in intervals]),
            "chunks_slower_than_realtime_steady": int(sum(c["wall_ms"] > 1e3 * chunk_s for c in steady)),
            "realtime_factor_steady_p50": (pct([c["wall_ms"] for c in steady]) or {}).get("p50", float("nan"))
            / (1e3 * chunk_s),
        }
        per_stage = {}
        for name in sorted({s["stage"] for s in stages}):
            vals = [s["gpu_ms"] for s in stages if s["stage"] == name and s["chunk"] >= 3]
            if not vals:
                vals = [s["gpu_ms"] for s in stages if s["stage"] == name]
            per_stage[name] = pct(vals)
        result["summary"]["stage_gpu_ms_steady"] = per_stage
        dit_per_chunk = [sum(s["gpu_ms"] for s in stages if s["stage"] == "dit_step" and s["chunk"] == c["chunk"])
                         for c in steady]
        result["summary"]["dit_gpu_ms_per_chunk_steady"] = pct(dit_per_chunk)
        result["schedule"] = schedule(chunks, aura.fps)
        compute = [c["wall_ms"] / 1e3 for c in chunks]
        lat = simulate_live(compute, chunk_s)
        result["simulated_live"] = {
            "note": "audio of chunk r complete at (r+1)*chunk_s; latency = chunk ready - its audio complete; "
                    "chunk 0 wall includes Mimi/T5/ref encode of the whole file (offline audio path)",
            "latency_s": lat, "latency_s_stats": pct(lat), "latency_growth_s_per_chunk":
                float(np.polyfit(np.arange(len(lat)), lat, 1)[0]) if len(lat) > 2 else None}
        result["telemetry"] = tel.summary(t_start, t_end)
        result["status"] = "ok"
        if args.save_video and frames:
            os.makedirs("media/generated", exist_ok=True)
            clip = f"media/generated/aura_{args.tag}.mp4"
            save_clip(clip, frames, aura.fps, args.audio, args.save_video)
            result["video_sample"] = clip
    except torch.OutOfMemoryError as e:
        result["status"] = "oom"
        result["error"] = str(e)[:2000]
        result["memory_at_oom_gib"] = {"allocated": torch.cuda.memory_allocated() / 2**30,
                                       "reserved": torch.cuda.memory_reserved() / 2**30,
                                       "peak_allocated": torch.cuda.max_memory_allocated() / 2**30}
    finally:
        tel.stop()
        result["telemetry_samples_total"] = len(tel.rows)
        os.makedirs("results", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1)
        print("wrote", out_path, "status", result["status"])
    return result


if __name__ == "__main__":
    # Self-checks of the pure helpers before touching the GPU path.
    sch = schedule([{"ready_s": 1.0, "frames": 13}, {"ready_s": 1.5, "frames": 16}, {"ready_s": 3.0, "frames": 16}], 16)
    assert sch["frames"] == 45
    # Chunk 2 (first frame index 29) is ready 2.0 s after chunk 0 but due at 29/16 = 1.8125 s -> needs B >= 0.1875 s.
    assert abs(sch["min_startup_buffer_s_for_zero_late"] - (2.0 - 29 / 16)) < 1e-9
    # Only frames 29-31 have negative slack at B=0 (frame 32 is due exactly at 2.0 s, not late).
    assert sch["late_frames_by_buffer"]["0"] == 3 and sch["late_frames_by_buffer"]["0.25"] == 0
    assert simulate_live([0.5, 0.5, 0.5], 1.0) == [0.5, 0.5, 0.5]
    assert simulate_live([1.5, 1.5], 1.0) == [1.5, 2.0]
    res = main()
    if res["status"] == "ok":
        chunks = res["chunks"]
        assert len(chunks) == res["config"]["chunks"], "every requested chunk must be produced"
        assert chunks[0]["frames"] == 13 and all(c["frames"] == 16 for c in chunks[1:]), "13 then 16 frames per chunk"
        assert all(b["ready_s"] > a["ready_s"] for a, b in zip(chunks, chunks[1:])), "ready times must increase"
        n_steps = sum(1 for s in res["stages_raw"] if s["stage"] == "dit_step")
        k = len(res["model_config"]["steps"])
        assert n_steps == k * len(chunks), f"expected {k} DiT steps per chunk, got {n_steps}"
        assert res["telemetry"]["samples"] > 0, "telemetry must have samples"
    print("ok")
