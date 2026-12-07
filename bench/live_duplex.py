"""Phase 4 end to end: Moshi speaks live, AURA renders its face from Moshi's streamed codebook-0 tokens.

Process "moshi" (--moshi-device): Moshi on its real 80 ms clock (user audio arrives live: a LibriSpeech clip, then
silence). Every generated frame's codebook-0 token goes to the face process with its wall-clock time; the agent PCM
is kept. Process "face" (main): AURA engine (DiT on cuda:0, VAE on --vae-device) builds causal features token by token
(bench/token_features.py) and runs chunk r as soon as its tokens are in.

Measured per chunk r (wall clock shared by both processes, time.time()):
  tok_done(r)   when the last token chunk r needs arrived
  frames(r)     when chunk r's frames are on the CPU
  D_r = frames(r) - (T0 + r * 1.0 s): how late chunk r's frames are relative to the start of its agent audio being
        generated. Playing Moshi's voice delayed by D = max_r D_r keeps lips in sync with no stalls: D is the added
        conversational latency of the face.
Also: causal-vs-offline feature difference on the same tokens, and an mp4 (first --clip-s seconds) of the face with
the agent audio aligned.

Usage: python bench/live_duplex.py --steps 4 --vae-device cuda:1 --moshi-device cuda:1 --seconds 24 --tag l40sx2_s4
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PATCHES = "bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention"


def moshi_proc(args, q, t0_holder, barrier):
    import torch
    from moshi.models import LMGen, loaders
    from moshi.run_inference import get_condition_tensors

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
    n_frames = int(args.seconds * mimi.frame_rate)
    user = read_wav(args.user_audio, mimi.sample_rate)[: int(args.user_s * mimi.sample_rate)]
    audio = np.zeros((n_frames + 40) * frame_n, dtype=np.float32)
    audio[: len(user)] = user
    audio_t = torch.from_numpy(audio).to(dev)[None, None]
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():
        for f in range(30):  # warm-up on silence
            c = mimi.encode(torch.zeros(1, 1, frame_n, device=dev))
            tok = lm_gen.step(c[:, :, :1])
            if tok is not None:
                mimi.decode(tok[:, 1:])
        torch.cuda.synchronize()
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        torch.manual_seed(SEED)
        barrier.wait()
        t0 = time.time()
        t0_holder.value = t0
        pcm_out, compute = [], []
        for f in range(n_frames):
            due = t0 + f * 0.08
            if time.time() < due:
                time.sleep(due - time.time())
            s = time.time()
            codes = mimi.encode(audio_t[..., f * frame_n:(f + 1) * frame_n])
            if f == 0:
                mimi.reset_streaming()
            tokens = lm_gen.step(codes[:, :, :1])
            if tokens is None:
                pcm_out.append(np.zeros(frame_n, dtype=np.float32))
                q.put((f, None, time.time()))
                continue
            pcm = mimi.decode(tokens[:, 1:])
            tok0 = int(tokens[0, 1, 0])
            torch.cuda.synchronize(dev)
            e = time.time()
            compute.append(1e3 * (e - s))
            q.put((f, tok0, e))
            pcm_out.append(pcm[0, 0].float().cpu().numpy())
    q.put(("done", np.concatenate(pcm_out), compute))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--vae-device", default="cuda:1")
    p.add_argument("--moshi-device", default="cuda:1")
    p.add_argument("--seconds", type=float, default=24)
    p.add_argument("--user-s", type=float, default=6)
    p.add_argument("--user-audio", default="media/clip4.wav")
    p.add_argument("--image", default="media/ref_sample_1.png")
    p.add_argument("--warm-audio", default="media/clip1.wav")
    p.add_argument("--clip-s", type=float, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-patch", default="", help="e.g. fpb2w2: smaller chunks at inference (bench/aura_patches.py)")
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    ctx = mp.get_context("spawn")
    q, t0_holder, barrier = ctx.Queue(), ctx.Value("d", 0.0), ctx.Barrier(2)
    proc = ctx.Process(target=moshi_proc, args=(args, q, t0_holder, barrier))
    proc.start()

    import torch

    from aura_bench import metadata, pct, save_clip
    from engine import FaceEngine, build, make_decoder, offline_features, run
    from token_features import TokenFeatures, measure

    bargs = argparse.Namespace(patches=PATCHES, compile=True, steps=args.steps)
    aura, info = build(bargs)
    if args.chunk_patch:
        info.update(__import__("aura_patches").apply(aura, [args.chunk_patch]))
    fpc = aura.cfg.vae_stride[0] * aura.cfg.frames_per_block  # video frames per chunk
    chunk_s = fpc / aura.cfg.fps
    vae_dev = torch.device(args.vae_device)
    stand_in, dec = make_decoder(aura, vae_dev)
    if vae_dev != aura.device:
        apply = __import__("aura_patches").apply
        apply(stand_in, [x for x in PATCHES.split(",") if x.startswith("vae_")])
    feats, _ = offline_features(aura, args.warm_audio)
    run(FaceEngine(aura, args.image, args.seed), feats, 5, "serial", False, stand_in, dec)  # warm-up / compile
    eng = FaceEngine(aura, args.image, args.seed)
    stand_in.vae.model.clear_cache()
    tf = TokenFeatures(aura.audio_features.model, aura.cfg.fps, fpc, aura.device)
    side = torch.cuda.Stream(device=vae_dev)
    work, frames_cpu, frames_at = __import__("queue").Queue(), {}, {}

    def worker():
        while True:
            item = work.get()
            if item is None:
                return
            r, x0, ev = item
            with torch.cuda.device(vae_dev), torch.cuda.stream(side):
                side.wait_event(ev)
                video = dec(x0.to(vae_dev, non_blocking=True), r == 0)
                side.synchronize()
            frames_cpu[r] = video.cpu()
            frames_at[r] = time.time()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    barrier.wait()
    n_chunks = int((args.seconds - 1) / chunk_s)
    tokens, tok_time, tok_done, r = [], [], {}, 0
    agent_pcm, moshi_compute = None, []
    while True:
        item = q.get(timeout=120)
        if item[0] == "done":
            _, agent_pcm, moshi_compute = item
            break
        f, tok, t = item
        tok = tok if tok is not None else (tokens[-1] if tokens else 0)  # pre-speech frames: repeat (silence proxy)
        tokens.append(tok)
        tok_time.append(t)
        tf.push(torch.tensor([tok]))
        while r < n_chunks and tf.ready(r):
            tok_done[r] = time.time()
            x0 = eng.denoise(tf.chunk(r))
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
            work.put((r, x0, ev))
            r += 1
    work.put(None)
    th.join()
    proc.join(timeout=60)
    t0 = t0_holder.value
    rows = []
    for k in range(r):
        # Producer-side time the last token chunk k needs was generated (Moshi process clock after decode+sync):
        # includes any queue backlog the consumer-side stamp misses (Codex review).
        need = tf.frames_needed(k) - 1
        tok_prod = tok_time[need] if need < len(tok_time) else tok_done[k]
        # Display deadline of chunk k's first frame: frames are shown at index/fps and the first chunk emits fpc-3
        # frames, so chunk k's first frame index is k*fpc-3 (k >= 1).
        first_idx = 0 if k == 0 else k * fpc - 3
        rows.append({"chunk": k, "tok_done_s": tok_done[k] - t0, "tok_produced_s": tok_prod - t0,
                     "queue_gap_s": tok_done[k] - tok_prod, "frames_s": frames_at[k] - t0,
                     "D_s": frames_at[k] - (t0 + k * chunk_s),
                     "D_display_s": frames_at[k] - (t0 + first_idx / aura.cfg.fps),
                     "tokens_to_frames_s": frames_at[k] - tok_done[k],
                     "produced_to_frames_s": frames_at[k] - tok_prod})
    D = [x["D_s"] for x in rows]
    steady = rows[3:]
    feat_cmp = measure(aura, torch.tensor(tokens), min(r, 12)) if fpc == 16 else []
    out = {
        "tag": args.tag, "metadata": metadata(args), "config": vars(args), "patches": info,
        "steps": list(aura.cfg.denoising_steps), "chunk_seconds": chunk_s, "chunks_rendered": r, "chunks": rows,
        "D_s_all": pct(D), "D_s_steady": pct([x["D_s"] for x in steady]),
        "voice_delay_needed_s": max(D) if D else None,
        "D_display_s_steady": pct([x["D_display_s"] for x in steady]),
        "voice_delay_needed_display_s": max(x["D_display_s"] for x in rows) if rows else None,
        "queue_gap_s_steady": pct([x["queue_gap_s"] for x in steady]),
        "produced_to_frames_s_steady": pct([x["produced_to_frames_s"] for x in steady]),
        "gpu_seconds_per_conversation_second": 3.0,  # 3 GPUs held for the whole call (DiT, VAE, Moshi)
        "tokens_to_frames_s_steady": pct([x["tokens_to_frames_s"] for x in steady]),
        "moshi_compute_ms": pct(moshi_compute),
        "moshi_late_frames": int(sum(c > 80.0 for c in moshi_compute)),
        "causal_vs_offline_features": feat_cmp,
        "note": "D_r = frames-ready time of chunk r minus the time chunk r's agent audio started being generated "
                "(Moshi paced on its 80 ms clock). Delaying Moshi's voice by max D keeps lip sync with no stalls.",
    }
    if frames_cpu:
        import soundfile as sf

        wav = "/tmp/agent.wav"
        sf.write(wav, agent_pcm, 24000, subtype="PCM_16")
        os.makedirs("media/generated", exist_ok=True)
        out["clip"] = f"media/generated/live_duplex_{args.tag}.mp4"
        save_clip(out["clip"], [frames_cpu[k] for k in range(r)], aura.fps, wav, args.clip_s)
    with open(f"results/live_duplex_{args.tag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{args.tag}: chunks {r}, voice delay needed {out['voice_delay_needed_s']:.3f} s, D steady p50 "
          f"{out['D_s_steady']['p50']:.3f} max {out['D_s_steady']['max']:.3f}, tokens->frames p50 "
          f"{out['tokens_to_frames_s_steady']['p50']:.3f} | moshi late {out['moshi_late_frames']}/{len(moshi_compute)}"
          f" p99 {out['moshi_compute_ms']['p99']:.1f} ms | chunk {chunk_s:.2f} s | display-D max "
          f"{out['voice_delay_needed_display_s']:.3f} | queue gap p50 {out['queue_gap_s_steady']['p50']:.3f}")
    return out


if __name__ == "__main__":
    out = main()
    assert out["chunks_rendered"] >= (out["config"]["seconds"] - 3) / out["chunk_seconds"], "face must keep up with Moshi"
    assert all(x["frames_s"] > x["tok_done_s"] for x in out["chunks"])
    print("ok")
