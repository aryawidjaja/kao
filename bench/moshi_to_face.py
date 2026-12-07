"""Phase 4: drive AURA-1.3B from Moshi's own speech tokens vs from its decoded audio (re-encoded by Mimi).

On one GPU container:
1. Moshi (kyutai/moshiko-pytorch-bf16, loaded the way moshi.server / moshi-rt bench/common.py do) listens to a
   LibriSpeech clip as the user for --user-s seconds, then to silence, for --total-s seconds, one 80 ms frame at a
   time. Per frame we keep its 8 output audio codebooks, the decoded PCM and timings (lm step, mimi decode).
2. Moshi is freed. AURA's Mimi (same checkpoint, num_codebooks=1) re-encodes the agent PCM; we report codebook-0
   agreement between Moshi's emitted tokens and the re-encoded tokens at lags -4..+4 frames.
3. AURA renders the agent speech twice with the same seed:
   A "tokens": Mimi's encode is replaced by Moshi's emitted codebook-0 tokens (no Mimi encoder in the path;
      aura/audio.py:23-30 then applies decode_latent + its own resampling unchanged),
   B "waveform": AURA as released, encoding the agent PCM (a cascade would do this),
   plus B with seed+1000 as the seed floor. Matched-input comparison A vs B per chunk.
4. Saves the first --clip-s seconds of A and B as mp4 with the agent audio, for lip-sync scoring.

AURA code is Snap Inc. Non-Commercial licensed and is only called/wrapped here.
Usage: python bench/moshi_to_face.py --user-audio media/clip4.wav --image media/ref_sample_1.png --tag l40s
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aura_bench import metadata, pct, preencode_t5  # noqa: E402
from aura_patches import apply as apply_patches  # noqa: E402
from quality_pair import compare  # noqa: E402

SEED = 42424242  # moshi.server's seed (moshi-rt bench/common.py)


def read_wav(path, sr):
    import librosa

    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def write_wav(path, pcm, sr):
    import soundfile as sf

    sf.write(path, pcm, sr, subtype="PCM_16")


def run_moshi(user_wav, total_s, user_s, device="cuda"):
    from moshi.models import LMGen, loaders
    from moshi.run_inference import get_condition_tensors

    torch.manual_seed(SEED)
    info = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO)
    mimi = info.get_mimi(device=device)
    lm = info.get_moshi(device=device, dtype=torch.bfloat16)
    cond = get_condition_tensors(info.model_type, lm, batch_size=1, cfg_coef=1.0)
    lm_gen = LMGen(lm, cfg_coef=1.0, condition_tensors=cond, **info.lm_gen_config)
    frame_n = int(mimi.sample_rate / mimi.frame_rate)
    n_frames = int(total_s * mimi.frame_rate)
    user = np.zeros(n_frames * frame_n, dtype=np.float32)
    u = user_wav[: int(user_s * mimi.sample_rate)]
    user[: len(u)] = u
    user_t = torch.from_numpy(user).to(device)[None, None]
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    codes_out, pcm_out, step_ms, decode_ms = [], [], [], []
    with torch.no_grad():
        for f in range(n_frames):
            codes = mimi.encode(user_t[..., f * frame_n:(f + 1) * frame_n])
            if f == 0:
                mimi.reset_streaming()  # moshi.server drops the first frame's encoder state (moshi-rt stream_bench)
            s0, s1, s2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            s0.record()
            tokens = lm_gen.step(codes[:, :, :1])
            s1.record()
            if tokens is None:
                torch.cuda.synchronize()
                continue
            pcm = mimi.decode(tokens[:, 1:])
            s2.record()
            torch.cuda.synchronize()
            step_ms.append(s0.elapsed_time(s1))
            decode_ms.append(s1.elapsed_time(s2))
            codes_out.append(tokens[0, 1:, 0].cpu())
            pcm_out.append(pcm[0, 0].float().cpu())
    codes_out = torch.stack(codes_out, dim=1)  # [8, T]
    pcm_out = torch.cat(pcm_out).numpy()
    sr = mimi.sample_rate
    del lm_gen, lm, mimi
    torch.cuda.empty_cache()
    return codes_out, pcm_out, sr, {"lm_step_ms": pct(step_ms), "mimi_decode_ms": pct(decode_ms),
                                    "frames": len(step_ms), "frame_rate_hz": 12.5}


def token_agreement(a, b, max_lag=4):
    """Fraction of equal tokens between 1-D int sequences a (Moshi) and b (re-encoded) at b shifted by lag."""
    out = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[: len(a) - lag], b[lag:]
        else:
            x, y = a[-lag:], b[: len(b) + lag]
        n = min(len(x), len(y))
        out[lag] = float((x[:n] == y[:n]).float().mean()) if n else float("nan")
    best = max(out, key=lambda k: out[k])
    return {"by_lag": out, "best_lag_frames": best, "best_agreement": out[best]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user-audio", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--total-s", type=float, default=24.0)
    p.add_argument("--user-s", type=float, default=8.0)
    p.add_argument("--chunks", type=int, default=12)
    p.add_argument("--clip-s", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", required=True)
    args = p.parse_args()

    out = {"tag": args.tag, "metadata": metadata(args), "config": vars(args)}
    t0 = time.perf_counter()
    user = read_wav(args.user_audio, 24000)
    codes, pcm, sr, moshi_timing = run_moshi(user, args.total_s, args.user_s)
    out["moshi"] = {**moshi_timing, "wall_s": time.perf_counter() - t0, "agent_seconds": len(pcm) / sr,
                    "agent_rms": float(np.sqrt(np.mean(pcm**2))), "codebook0": codes[0].tolist()}
    os.makedirs("media/generated", exist_ok=True)
    agent_wav = "/tmp/moshi_agent.wav"  # generated audio stays in the container
    write_wav(agent_wav, pcm, sr)

    from aura import Aura
    from aura import pipeline as aura_pipeline

    preencode_t5(aura_pipeline)
    aura = Aura("aura-1.3b")
    apply_patches(aura, ["bf16_linear"])  # bit-identical (results/quality_l40s_bf16_linear.json)

    # Re-encode the agent PCM with AURA's own Mimi (num_codebooks=1) and compare with Moshi's codebook 0.
    mimi1 = aura.audio_features.model
    with torch.no_grad():
        wav_t = torch.from_numpy(pcm).to(aura.device)[None, None]
        re_codes = mimi1.encode(wav_t)[0, 0].cpu()  # [T]
    out["token_agreement_codebook0"] = token_agreement(codes[0], re_codes)

    def render(seed, use_tokens):
        orig_encode = mimi1.encode
        if use_tokens:
            def encode_from_tokens(wav):
                t = int(np.ceil(wav.shape[-1] / 1920))
                tok = codes[0][:t]
                if len(tok) < t:
                    tok = torch.cat([tok, tok[-1:].repeat(t - len(tok))])
                return tok.view(1, 1, -1).to(wav.device)
            mimi1.encode = encode_from_tokens
        lat, frames = [], []
        orig_decode = aura.decode

        def decode(latents, first):
            lat.append(latents.detach().float().cpu())
            return orig_decode(latents, first)

        aura.decode = decode
        try:
            for video in aura.generate(args.image, agent_wav, num_chunks=args.chunks, seed=seed):
                frames.append(video)
        finally:
            aura.decode, mimi1.encode = orig_decode, orig_encode
        u8 = [((v.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) for v in frames]
        return (lat, u8), frames

    a, frames_a = render(args.seed, use_tokens=True)
    b, frames_b = render(args.seed, use_tokens=False)
    floor, _ = render(args.seed + 1000, use_tokens=False)
    out["tokens_vs_waveform"] = compare(b, a)
    out["seed_floor_waveform"] = compare(b, floor)

    from aura_bench import save_clip

    for name, fr in (("tokens", frames_a), ("waveform", frames_b)):
        path = f"media/generated/moshi_face_{args.tag}_{name}.mp4"
        save_clip(path, fr, aura.fps, agent_wav, args.clip_s)
        out[f"clip_{name}"] = path
    os.makedirs("results", exist_ok=True)
    path = f"results/moshi_to_face_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    ta = out["token_agreement_codebook0"]
    print("moshi lm step ms", out["moshi"]["lm_step_ms"]["p50"], "decode ms", out["moshi"]["mimi_decode_ms"]["p50"])
    print("codebook0 agreement best lag", ta["best_lag_frames"], "rate", round(ta["best_agreement"], 4))
    for k in ("tokens_vs_waveform", "seed_floor_waveform"):
        s = out[k]
        print(f"{k:22s} relL1 {s['latent_rel_l1_mean']:.3f} psnr_min {s['psnr_db_min']:.2f}")
    print("wrote", path)
    return out


if __name__ == "__main__":
    ta = token_agreement(torch.tensor([1, 2, 3, 4, 5]), torch.tensor([0, 1, 2, 3, 4]))
    assert ta["best_lag_frames"] == 1 and ta["best_agreement"] == 1.0
    out = main()
    assert out["moshi"]["frames"] > 100, "Moshi must have produced speech frames"
    assert out["seed_floor_waveform"]["latent_rel_l1_mean"] > 0
    print("ok")
