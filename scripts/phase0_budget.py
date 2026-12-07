"""Analytic compute, memory and deadline budget for AURA-1.3B streaming (no GPU, no weights).

Everything here is arithmetic on the released config and checkpoint header, so it is an estimate, not a
measurement. Phase 1 measures the real numbers on an L4 and checks them against this.

Sources (opened 2026-11-27):
- kyutai-labs/aura @ 10c885c8e: aura/configs.py:9,41-46,50-70 (dims, chunk, window, steps), aura/kv_cache.py:40-42
  (cache shape), aura/model.py:130-167,287-305 (block and audio injector), aura/pipeline.py:51,60-64,113
- kyutai/AURA-1.3B stage2_dmd/step-6500_ema_merged.safetensors header: 1.5846B params, all F32
- HF file sizes: Wan2.1_VAE.pth 0.508 GB, models_t5_umt5-xxl-enc-bf16.pth 11.362 GB,
  Mimi tokenizer-e351c8d8-checkpoint125.safetensors 0.385 GB
- Peak dense tensor TFLOPS (vendor pages list "with sparsity"; dense is half): L4 BF16 121, FP8 242.5
  (nvidia.com/en-us/data-center/l4); L40S BF16 362.05 (…/l40s); H100 SXM BF16 989.5 (…/h100)
- Paper arXiv 2611.26540v1 Sec. 4.2: AURA 1.3B DiT 28.8 fps, VAE 96.9 fps, 20.7 fps end-to-end, 576x576, H100

Usage: .venv/bin/python scripts/phase0_budget.py   (writes results/phase0_budget.json)
"""

import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta

# --- AURA-1.3B config (aura/configs.py) ---
DIM, FFN, HEADS, LAYERS = 1536, 8960, 12, 30
AUDIO_LAYERS = 11  # len(audio_inject_layers)
VAE_STRIDE = (4, 8, 8)
PATCH = (1, 2, 2)
FRAMES_PER_BLOCK = 4  # latent frames per chunk
KV_SLOTS = 3  # anchor block + previous block + current block (kv_window=2, plus anchor)
STEPS = 4
FPS = 16
TEXT_LEN = 512
AUDIO_TOKENS_PER_LATENT = 5  # num_tokens=4 local tokens + 1 padding token (model.py:224)
PARAMS_F32 = 1.5846e9  # checkpoint header

GPUS = {  # dense peak TFLOPS
    "L4 bf16": 121.0,
    "L4 fp8": 242.5,
    "L40S bf16": 362.05,
    "H100 SXM bf16": 989.5,
}


def tokens(width, height):
    lat_h, lat_w = height // VAE_STRIDE[1], width // VAE_STRIDE[2]
    per_frame = (lat_h // PATCH[1]) * (lat_w // PATCH[2])
    return per_frame, per_frame * FRAMES_PER_BLOCK


def forward_flops(width, height, cached_blocks):
    """FLOPs of one DiT forward for one chunk, with `cached_blocks` blocks valid in the KV cache
    (current one included). Multiply-add = 2 FLOPs."""
    per_frame, block = tokens(width, height)
    q = block + per_frame  # noisy tokens + reference frame tokens (model.py:320)
    k = cached_blocks * block + per_frame  # cache[:end] + reference frame (model.py:155)
    lin_self = 2 * q * 4 * DIM * DIM  # q, k, v, o
    lin_cross = 2 * q * 2 * DIM * DIM + 2 * TEXT_LEN * 2 * DIM * DIM  # q, o on tokens; k, v on text
    lin_ffn = 2 * q * 2 * DIM * FFN
    attn_self = 2 * 2 * q * k * DIM  # QK^T and PV
    attn_text = 2 * 2 * q * TEXT_LEN * DIM
    per_layer = {
        "linear": lin_self + lin_cross + lin_ffn,
        "self_attention": attn_self,
        "text_attention": attn_text,
    }
    out = {key: v * LAYERS for key, v in per_layer.items()}
    # Audio injector (model.py:245-254, 298-305): the AdaLN linear projects one global audio embedding per latent
    # frame (4 rows, broadcast to the frame's tokens; corrected 2026-11-27), cross-attn q/o on
    # block tokens, k/v on 5 audio tokens per latent frame, attention per latent frame.
    audio_kv = FRAMES_PER_BLOCK * AUDIO_TOKENS_PER_LATENT
    out["audio_injector"] = AUDIO_LAYERS * (
        2 * FRAMES_PER_BLOCK * DIM * 2 * DIM  # AdaLN linear on 4 global embeddings
        + 2 * block * 2 * DIM * DIM  # q and o projections
        + 2 * audio_kv * 2 * DIM * DIM  # k and v projections of the audio tokens
        + 2 * 2 * block * AUDIO_TOKENS_PER_LATENT * DIM  # QK^T and PV, per latent frame
    )
    out["total"] = sum(out.values())
    return out


def kv_cache_bytes(width, height):
    _, block = tokens(width, height)
    return LAYERS * 2 * KV_SLOTS * block * DIM * 2  # k and v, bf16 (kv_cache.py:40-42)


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    wib = timezone(timedelta(hours=7))
    res = {}
    for w, h in [(576, 576), (768, 512)]:
        per_frame, block = tokens(w, h)
        steady = forward_flops(w, h, KV_SLOTS)
        first = forward_flops(w, h, 1)
        chunk_steady = STEPS * steady["total"]
        frames_per_chunk = VAE_STRIDE[0] * FRAMES_PER_BLOCK  # 16 (first chunk: 13)
        deadline_s = frames_per_chunk / FPS
        floors = {
            g: {
                "dit_chunk_ms_at_100pct_peak": 1e3 * chunk_steady / (tf * 1e12),
                "fraction_of_chunk_deadline": chunk_steady / (tf * 1e12) / deadline_s,
            }
            for g, tf in GPUS.items()
        }
        res[f"{w}x{h}"] = {
            "tokens_per_latent_frame": per_frame,
            "tokens_per_chunk": block,
            "query_tokens": block + per_frame,
            "key_tokens_steady": KV_SLOTS * block + per_frame,
            "forward_tflop_steady": {k: v / 1e12 for k, v in steady.items()},
            "forward_tflop_first_chunk": first["total"] / 1e12,
            "chunk_tflop_steady_4_steps": chunk_steady / 1e12,
            "video_frames_per_chunk": frames_per_chunk,
            "chunk_deadline_ms": 1e3 * deadline_s,
            "floors_dit_only": floors,
            "kv_cache_gb": kv_cache_bytes(w, h) / 1e9,
        }

    # Implied H100 utilisation from the paper's DiT-only 28.8 fps at 576x576.
    sq = res["576x576"]
    dit_chunk_s_h100 = 16 / 28.8
    implied_mfu = sq["chunk_tflop_steady_4_steps"] / dit_chunk_s_h100 / GPUS["H100 SXM bf16"]
    # Same utilisation carried to the L4 (a guess; the L4 is power capped at 72 W, so likely worse).
    l4_dit_chunk_ms_same_mfu = 1e3 * sq["chunk_tflop_steady_4_steps"] / (implied_mfu * GPUS["L4 bf16"])

    # Weight traffic per forward: fp32 weights under bf16 autocast with requires_grad=False are re-cast on
    # every call (torch v2.8.0 aten/src/ATen/autocast_mode.cpp:124-127 needs requires_grad for the cache).
    traffic_fp32_autocast = PARAMS_F32 * (4 + 2 + 2)  # read fp32, write bf16, GEMM reads bf16
    traffic_bf16 = PARAMS_F32 * 2
    l4_bw = 300e9

    memory_gb = {
        "dit_weights_fp32_as_loaded": PARAMS_F32 * 4 / 1e9,
        "umt5_xxl_encoder_bf16_on_gpu": 11.362,
        "wan21_vae_file": 0.508,
        "mimi_file": 0.385,
        "kv_cache_576x576": sq["kv_cache_gb"],
    }
    memory_gb["sum_before_activations"] = sum(memory_gb.values())

    out = {
        "kind": "analytic estimate (no GPU run, no weights downloaded)",
        "model": "kyutai/AURA-1.3B stage2_dmd/step-6500_ema_merged.safetensors",
        "aura_code_commit": "10c885c8e4c51629d119a8b0345657b0eff4e866",
        "config": {"dim": DIM, "ffn": FFN, "heads": HEADS, "layers": LAYERS, "steps": STEPS, "fps": FPS,
                   "latent_frames_per_chunk": FRAMES_PER_BLOCK, "kv_slots": KV_SLOTS},
        "per_resolution": res,
        "paper_h100": {"dit_fps": 28.8, "vae_fps": 96.9, "end_to_end_fps": 20.7, "resolution": "576x576",
                       "implied_dit_mfu": implied_mfu},
        "l4_dit_chunk_ms_if_same_mfu_as_paper_h100": l4_dit_chunk_ms_same_mfu,
        "weight_traffic_per_forward_gb": {"fp32_autocast_recast": traffic_fp32_autocast / 1e9,
                                          "bf16_weights": traffic_bf16 / 1e9},
        "l4_weight_traffic_ms_per_chunk": {"fp32_autocast_recast": 1e3 * STEPS * traffic_fp32_autocast / l4_bw,
                                           "bf16_weights": 1e3 * STEPS * traffic_bf16 / l4_bw},
        "memory_gb": memory_gb,
        "metadata": {
            "machine": "MacBook (local arithmetic only)",
            "git_hash": git_hash(),
            "command": " ".join([".venv/bin/python"] + sys.argv),
            "python": sys.version.split()[0],
            "date_wib": datetime.now(wib).isoformat(timespec="seconds"),
            "gpu": "none",
        },
    }
    with open("results/phase0_budget.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    out = main()
    sq = out["per_resolution"]["576x576"]
    # Self-checks against hand arithmetic and the released config.
    assert sq["tokens_per_latent_frame"] == 1296 and sq["tokens_per_chunk"] == 5184
    assert out["per_resolution"]["768x512"]["tokens_per_latent_frame"] == 1536
    assert sq["chunk_deadline_ms"] == 1000.0 and sq["video_frames_per_chunk"] == 16
    linear_per_layer_params = 4 * DIM * DIM * 2 + 2 * DIM * FFN  # self + cross attn + ffn
    assert abs(linear_per_layer_params * LAYERS / 1e9 - 1.393) < 0.01, "block params must match the header (1393M)"
    assert 0.1 < out["paper_h100"]["implied_dit_mfu"] < 0.6, "implied H100 utilisation should be plausible"
    print(json.dumps({k: out[k] for k in ["paper_h100", "l4_dit_chunk_ms_if_same_mfu_as_paper_h100",
                                          "l4_weight_traffic_ms_per_chunk", "memory_gb"]}, indent=1))
    for r, v in out["per_resolution"].items():
        print(r, "chunk TFLOP", round(v["chunk_tflop_steady_4_steps"], 1), "attn share",
              round(v["forward_tflop_steady"]["self_attention"] / v["forward_tflop_steady"]["total"], 2),
              {g: round(f["dit_chunk_ms_at_100pct_peak"]) for g, f in v["floors_dit_only"].items()})
    print("ok")
