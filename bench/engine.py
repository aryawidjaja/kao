"""kao streaming face engine: AURA-1.3B chunk loop with decoupled VAE decode (same GPU side stream or second GPU).

AURA's `Aura.generate` (aura/pipeline.py:103-163) runs, per chunk: noise -> audio tokens -> 4 predict-and-renoise DiT
steps over the rolling KV cache -> cache advance -> causal VAE decode -> synchronize -> copy to CPU. The decode then
blocks the next chunk. This engine drives the same AURA modules (model, KVCache, FlowSchedule, Aura.decode; AURA code
is Snap Inc. Non-Commercial licensed and is called, not copied) with the same sampling semantics, and lets the decode
of chunk r overlap the DiT of chunk r+1:
  serial  decode right after denoise (reference; checked bit-identical to Aura.generate by the self-test)
  stream  decode on a second CUDA stream of the same GPU
  2gpu    decode on cuda:1 with its own VAE copy (and feature cache), fed by a worker thread

Timing per chunk: audio-available time (paced mode), denoise start/end, frames-on-CPU time. The presentation schedule
and late frames are computed from frames-on-CPU times exactly as in bench/aura_bench.py.

Usage: python bench/engine.py --image media/ref_sample_1.png --audio media/clip1.wav --mode stream --steps 4 \
         --chunks 20 --patches bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention --compile --paced \
         --tag l40s_stream_4step
       python bench/engine.py --selftest ...   (bit-identity of the serial engine vs Aura.generate)
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import Telemetry, metadata, pct, preencode_t5, schedule  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402


class FaceEngine:
    def __init__(self, aura, image, seed=42):
        from aura.kv_cache import KVCache
        from aura.pipeline import DEFAULT_PROMPT

        self.aura, self.seed, cfg = aura, seed, aura.cfg
        self.cfg = cfg
        self.frames_per_chunk = cfg.vae_stride[0] * cfg.frames_per_block
        with torch.no_grad():
            ref = aura.load_image(image)
            self.ref_latent = torch.stack(aura.vae.encode(list(ref.to(cfg.vae_dtype))))
            self.context = aura.text_encoder([DEFAULT_PROMPT], aura.device)[0]
        _, _, _, h, w = ref.shape
        self.size = (int(w), int(h))
        self.lat_h, self.lat_w = h // cfg.vae_stride[1], w // cfg.vae_stride[2]
        tokens_per_frame = (self.lat_h // cfg.patch_size[1]) * (self.lat_w // cfg.patch_size[2])
        self.kv = KVCache(num_layers=cfg.num_layers, num_heads=cfg.num_heads, head_dim=cfg.dim // cfg.num_heads,
                          tokens_per_frame=tokens_per_frame, frames_per_block=cfg.frames_per_block,
                          window=cfg.kv_window, segment_frames=cfg.segment_frames,
                          ref_rope_offset=cfg.ref_rope_offset,
                          rope_max_block=cfg.segment_frames // cfg.frames_per_block - 1 if cfg.rope_reindex else None,
                          device=aura.device)
        aura.vae.model.clear_cache()
        self.r = 0

    @torch.no_grad()
    def denoise(self, features_chunk):
        """One chunk: features_chunk [1, layers, dim, frames_per_chunk] (bf16, on device) -> x0 latents [C, F, h, w]."""
        aura, cfg, r = self.aura, self.cfg, self.r
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = torch.Generator(aura.device).manual_seed(self.seed + r)
            x = torch.randn((cfg.in_dim, cfg.frames_per_block, self.lat_h, self.lat_w), dtype=torch.bfloat16,
                            device=aura.device, generator=gen)
            audio_tokens = aura.model.encode_audio(features_chunk)
            steps = cfg.denoising_steps
            for i, t in enumerate(steps):
                timestep = torch.full((1,), t, dtype=torch.long, device=aura.device)
                velocity = aura.model(x, timestep, self.context, self.ref_latent, audio_tokens, self.kv)
                x0 = (x.double() - aura.schedule.sigma(t) * velocity.double()).float()
                if i + 1 < len(steps):
                    sigma = aura.schedule.sigma(steps[i + 1])
                    noise = torch.randn(x0.shape, dtype=x0.dtype, device=aura.device, generator=gen)
                    x = (1 - sigma) * x0 + sigma * noise
            self.kv.advance()
        self.r += 1
        return x0


def offline_features(aura, audio_path):
    """Exactly AURA's feature path (pipeline.py:113-115): whole-file Mimi features at the video rate."""
    from aura.audio import to_video_rate

    fpc = aura.cfg.vae_stride[0] * aura.cfg.frames_per_block
    feats, n = to_video_rate(aura.audio_features(audio_path), aura.cfg.fps, fpc)
    return feats.to(aura.device, torch.bfloat16), n


def make_decoder(aura, device):
    """Aura.decode bound to a VAE on `device` (a second Wan2.1 VAE instance for cuda:1)."""
    from aura.pipeline import Aura

    if device == aura.device:
        stand_in = aura
    else:
        from aura.wan.vae2_1 import Wan2_1_VAE

        vae = Wan2_1_VAE(vae_pth=aura.vae_path, dtype=aura.cfg.vae_dtype, device=device)
        vae.model.clear_cache()  # creates the causal feature cache (_feat_map) Aura.decode expects
        stand_in = types.SimpleNamespace(vae=vae, cfg=aura.cfg)
    return stand_in, (lambda lat, first: Aura.decode(stand_in, lat, first))


def run(engine, feats, chunks, mode, paced, decode_stand_in, decode_fn, keep_frames=0):
    """Returns per-chunk records. Chunk r's audio is available at (r+1)*chunk_s after t_start when paced."""
    fps = engine.aura.fps
    chunk_s = engine.frames_per_chunk / fps
    recs, frames_out = [], []
    dec_dev = decode_stand_in.vae.model.conv2.weight.device
    side = torch.cuda.Stream(device=dec_dev) if mode in ("stream", "2gpu") else None
    work = queue.Queue()
    done = {}

    def finish(r, video):
        cpu = video.cpu()
        done[r] = time.perf_counter()
        if len(frames_out) * engine.frames_per_chunk < keep_frames:
            frames_out.append(cpu)

    def decode_worker():
        while True:
            item = work.get()
            if item is None:
                return
            r, x0, ready_ev = item
            with torch.cuda.device(dec_dev), torch.cuda.stream(side):
                side.wait_event(ready_ev)
                x0d = x0.to(dec_dev, non_blocking=True)
                video = decode_fn(x0d, r == 0)
                side.synchronize()
            finish(r, video)

    worker = None
    if mode in ("stream", "2gpu"):
        worker = threading.Thread(target=decode_worker, daemon=True)
        worker.start()
    t_start = time.perf_counter()
    for r in range(chunks):
        audio_ready = t_start + (r + 1) * chunk_s if paced else t_start
        now = time.perf_counter()
        if now < audio_ready:
            time.sleep(audio_ready - now)
        t0 = time.perf_counter()
        x0 = engine.denoise(feats[..., r * engine.frames_per_chunk:(r + 1) * engine.frames_per_chunk])
        if mode == "serial":
            video = decode_fn(x0.to(dec_dev), r == 0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            finish(r, video)
        else:
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()  # DiT of chunk r finished (the next DiT cannot start before anyway)
            t1 = time.perf_counter()
            work.put((r, x0, ev))
        recs.append({"chunk": r, "audio_ready_s": audio_ready - t_start, "denoise_start_s": t0 - t_start,
                     "denoise_end_s": t1 - t_start})
    if worker:
        work.put(None)
        worker.join()
    for rec in recs:
        rec["ready_s"] = done[rec["chunk"]] - t_start
        rec["frames"] = engine.frames_per_chunk - (engine.cfg.vae_stride[0] - 1 if rec["chunk"] == 0 else 0)
        rec["audio_to_frames_s"] = rec["ready_s"] - rec["audio_ready_s"]
    return recs, frames_out


def build(args):
    from aura import Aura
    from aura import pipeline as aura_pipeline
    from huggingface_hub import snapshot_download

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b", compile=args.compile)
    aura.vae_path = f"{snapshot_download(aura.cfg.wan_repo, allow_patterns=[aura.cfg.vae])}/{aura.cfg.vae}"
    info = apply_patches(aura, [x.strip() for x in args.patches.split(",")])
    if args.steps != 4:
        info.update(apply_patches(aura, ["steps3" if args.steps == 3 else "steps2"]))
    return aura, info


def selftest(args):
    """The serial engine must reproduce Aura.generate bit for bit (same features, seed, patches)."""
    aura, _ = build(args)
    ref = [v for v in aura.generate(args.image, args.audio, num_chunks=args.chunks, seed=args.seed)]
    eng = FaceEngine(aura, args.image, args.seed)
    feats, _ = offline_features(aura, args.audio)
    stand_in, dec = make_decoder(aura, aura.device)
    recs, frames = run(eng, feats, args.chunks, "serial", False, stand_in, dec, keep_frames=10**9)
    same = [bool(torch.equal(a, b)) for a, b in zip(ref, frames)]
    out = {"tag": args.tag, "selftest_identical_chunks": sum(same), "chunks": len(ref), "metadata": metadata(args)}
    print("engine serial vs Aura.generate identical chunks:", sum(same), "/", len(ref))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--mode", choices=["serial", "stream", "2gpu"], default="serial")
    p.add_argument("--steps", type=int, choices=[2, 3, 4], default=4)
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--patches", default="bf16_linear")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--paced", action="store_true", help="chunk r starts only once its audio has arrived (real clock)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--save-video", type=float, default=0.0)
    p.add_argument("--barrier", default="", help="directory for the co-location start barrier (bench/colocate.py)")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    os.makedirs("results", exist_ok=True)

    if args.selftest:
        out = selftest(args)
        with open(f"results/engine_selftest_{args.tag}.json", "w") as f:
            json.dump(out, f, indent=1)
        return out

    aura, info = build(args)
    dec_device = torch.device("cuda:1") if args.mode == "2gpu" else aura.device
    stand_in, dec = make_decoder(aura, dec_device)
    if args.mode == "2gpu":  # the second VAE gets the same VAE patches
        vae_patches = [x for x in args.patches.split(",") if x.startswith("vae_")]
        info["second_vae"] = apply_patches(stand_in, vae_patches)
    feats, n = offline_features(aura, args.audio)
    assert n >= args.warmup + args.chunks, f"audio too short: {n} chunks"

    # Warm-up (compile, cuDNN, allocator) always SERIAL from the main thread: torch.compile must not trace in two
    # threads at once (stream/2gpu warm-up crashed with "FX ... dynamo-optimized function", run_engine_1.log). The
    # serial path also warms the cuda:1 VAE in 2gpu mode. Then a fresh engine state for the timed run.
    eng = FaceEngine(aura, args.image, args.seed)
    run(eng, feats, args.warmup, "serial", False, stand_in, dec)
    eng = FaceEngine(aura, args.image, args.seed)
    stand_in.vae.model.clear_cache()
    if args.barrier:  # co-location runs (bench/colocate.py): start the timed run together with the Moshi process
        open(os.path.join(args.barrier, "engine.ready"), "w").close()
        while not os.path.exists(os.path.join(args.barrier, "moshi.ready")):
            time.sleep(0.05)
    tel = Telemetry()
    tel.start()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    recs, frames = run(eng, feats, args.chunks, args.mode, args.paced, stand_in, dec,
                       keep_frames=int(args.save_video * aura.fps))
    t1 = time.perf_counter()
    tel.stop()

    chunk_s = eng.frames_per_chunk / aura.fps
    steady = [r for r in recs if r["chunk"] >= 3]
    intervals = [b["ready_s"] - a["ready_s"] for a, b in zip(recs, recs[1:])]
    out = {
        "tag": args.tag, "metadata": metadata(args), "config": vars(args), "patches": info,
        "resolution": {"width": eng.size[0], "height": eng.size[1]}, "fps": aura.fps,
        "steps": list(aura.cfg.denoising_steps), "chunk_seconds_of_video": chunk_s,
        "chunks": recs,
        "summary": {
            "chunk_interval_ms_steady": pct([1e3 * x for x in intervals[3:]]),
            "denoise_ms_steady": pct([1e3 * (r["denoise_end_s"] - r["denoise_start_s"]) for r in steady]),
            "audio_to_frames_s_steady": pct([r["audio_to_frames_s"] for r in steady]) if args.paced else None,
            "audio_to_frames_s_all": pct([r["audio_to_frames_s"] for r in recs]) if args.paced else None,
            "intervals_over_chunk_duration": int(sum(x > chunk_s for x in intervals[3:])),
        },
        "schedule": schedule(recs, aura.fps),
        "peak_memory_gib": {str(d): torch.cuda.max_memory_allocated(d) / 2**30
                            for d in range(torch.cuda.device_count())},
        "telemetry": tel.summary(t0, t1),
        "note": "paced: chunk r may start only when its audio is complete at (r+1)*chunk_s; audio_to_frames = time "
                "from that moment until its frames are on the CPU. Unpaced: back-to-back throughput.",
    }
    if frames:
        from aura_bench import save_clip

        os.makedirs("media/generated", exist_ok=True)
        out["video_sample"] = f"media/generated/engine_{args.tag}.mp4"
        save_clip(out["video_sample"], frames, aura.fps, args.audio, args.save_video)
    with open(f"results/engine_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    s = out["summary"]
    print(f"{args.tag}: interval p50 {s['chunk_interval_ms_steady']['p50']:.0f} ms max "
          f"{s['chunk_interval_ms_steady']['max']:.0f} | denoise p50 {s['denoise_ms_steady']['p50']:.0f} | "
          f"min startup buffer {out['schedule']['min_startup_buffer_s_for_zero_late']:.2f} s | "
          + (f"audio->frames p50 {s['audio_to_frames_s_steady']['p50']:.3f} s max "
             f"{s['audio_to_frames_s_steady']['max']:.3f}" if args.paced else "unpaced"))
    return out


if __name__ == "__main__":
    out = main()
    if "selftest_identical_chunks" in out:
        assert out["selftest_identical_chunks"] == out["chunks"], "serial engine must equal Aura.generate"
    else:
        assert len(out["chunks"]) == out["config"]["chunks"]
        assert all(r["ready_s"] >= r["denoise_end_s"] for r in out["chunks"]), "frames cannot precede their DiT"
        assert out["schedule"]["frames"] == sum(r["frames"] for r in out["chunks"])
    print("ok")
