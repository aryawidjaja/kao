# kao report: a real-time face for a full-duplex voice, measured

Model: AURA-1.3B (Kyutai, arXiv 2611.26540, code `kyutai-labs/aura` @ `10c885c8e`, weights `kyutai/AURA-1.3B`),
576x576 at 16 fps, driven by Moshi (`kyutai/moshiko-pytorch-bf16`). Hardware: Modal L4 and L40S. Every number here is
in a JSON file under `results/` that records GPU, driver, package versions, command, seed and resolution. Dates:
27-28 Nov 2026.

## 1. Summary

1. AURA-1.3B as released makes one 1 s chunk of video in 3,253 ms on an L40S (p50) and does not load on a 24 GB L4.
2. Four runtime changes that keep the output identical or within noise bring the L40S to 1,324 ms. Dropping to 2
   denoising steps brings it to 918 ms p50 (max 923 ms): real time on one L40S.
3. On 12 paired clips, none of the changes moves SyncNet lip-sync confidence beyond the seed-to-seed spread. Fewer steps
   make frames blurrier (sharpness proxy -11.5 [-21.4, -3.2] at 2 steps).
4. With all 4 steps, splitting the transformer and the VAE over two L40S is real time (0 late frames at a 0.5 s
   playback buffer).
5. Live, with Moshi speaking on its own GPU and its tokens streamed into the face, lips stay in sync if the voice is
   delayed by 1.88 s (p50, max 2.03 s). Moshi misses none of its 80 ms deadlines.
6. The ~2 s comes from AURA's 1 s chunk (a chunk cannot start before its audio exists) plus about 0.9-1.3 s of
   rendering. Getting below it needs a model trained on shorter chunks.

## 2. What was measured, and how

- **Deadline.** A chunk is 4 latent frames = 16 video frames = 1.0 s (13 frames for the first chunk). A configuration is
  real time if steady chunks take under 1,000 ms. Each benchmark warms up (including `torch.compile`), then times 20
  chunks; it records per-chunk wall time, per-stage GPU time (CUDA events), the presentation schedule (frame *i* due at
  first-chunk-ready + buffer + *i*/16 s, late frames per buffer), and GPU telemetry every 100 ms
  ([`bench/aura_bench.py`](bench/aura_bench.py)).
- **Paced runs** start chunk *r* only once its second of audio has arrived on the wall clock; they report audio-complete
  to frames-on-CPU latency ([`bench/engine.py`](bench/engine.py)). Unpaced runs report throughput. The two are reported
  separately.
- **Matched-input checks** run the released pipeline and the variant with the same seed in one process, and compare
  final latents and displayed frames per chunk, against a determinism rerun and a seed floor (seed + 1000)
  ([`bench/quality_pair.py`](bench/quality_pair.py)).
- **Quality set.** 3 portraits x 2 LibriSpeech voices x 2 seeds = 12 clips of 93 frames per configuration, every
  configuration on the same inputs; SyncNet LSE-C/LSE-D and AV offset with `syncnet_python` @ `907c0b5` (its own
  pipeline resamples 16 fps to 25 fps); a sharpness proxy (Laplacian variance of the centre crop); paired deltas with
  bootstrap 95% CIs ([`bench/quality_set.py`](bench/quality_set.py),
  [`scripts/summarize_quality.py`](scripts/summarize_quality.py)).
- **Code changes** are applied at runtime to the installed AURA package, one name per change
  ([`bench/aura_patches.py`](bench/aura_patches.py)); AURA's code is not copied (Snap Inc. Non-Commercial License).

## 3. What the code does (read before measuring)

From a full read of the released code ([`scripts/phase0_budget.py`](scripts/phase0_budget.py),
`results/phase0_budget.json`):

- The checkpoint is FP32 (1,584,587,969 parameters, 6.34 GB) and stays FP32 on the GPU. Under bf16 autocast with
  `requires_grad=False`, PyTorch does not cache weight casts (`aten/src/ATen/autocast_mode.cpp:124-127`, torch v2.8.0),
  so every Linear is re-cast on every call.
- The umT5-XXL text encoder (11.36 GB) stays on the GPU though it runs once per prompt, and is built in FP32 on the GPU
  before casting (`aura/wan/t5.py:442-446`): a ~22.7 GB transient.
- RoPE is applied in float64 to the queries and to all cached keys, in every block of every step.
- A chunk is denoised jointly, so it needs its full second of audio before it can start.
- The audio features are Mimi's dequantised codebook 0 at 12.5 Hz (`aura/audio.py:11-30`), the same tokens Moshi emits.
- Analytic budget: a steady chunk is 150.5 TFLOP at 576x576 (53% self-attention). At 100% of the L4's dense BF16 peak
  (121 TFLOPS) that is 1,244 ms, so the L4 cannot be real time at 4 steps whatever the kernels. (An earlier version of
  this budget over-counted the audio injector; corrected.)

## 4. Speed

### 4.1 Baseline and profile

| GPU, as released | chunk p50 / max | DiT | VAE | peak memory | result |
|---|---|---|---|---|---|
| L40S | 3,253 / 3,269 ms | 2,057 ms | 1,037 ms | 32.3 GiB | `aura_l40s_eager_asreleased.json` |
| L4 | out of memory while loading (21.16 of 22.08 GiB) | – | – | – | `aura_l4_eager_asreleased.json` |

An operator profile of the eager L40S chunk (`profile_l40s_eager.json`) shows about 0.75 s of real math (flash attention
372 ms, GEMMs about 0.4 s) and at least 820 ms of float64 elementwise kernels, plus casts, copies and concatenations. The
chunk was bound by memory traffic and kernel overhead.

### 4.2 Ladder (L40S, cumulative)

| change | chunk p50 / max | DiT | VAE | exact? |
|---|---|---|---|---|
| as released | 3,253 / 3,269 | 2,057 | 1,037 | – |
| bf16 weight copies + umT5 pre-encode | (eager 3,187) | 1,989 | 1,039 | bit-identical (8/8 chunks; prompt embedding SHA equal) |
| + `torch.compile` | 2,098 / 2,126 | 906 | 1,034 | AURA's own option |
| + VAE dtype-preserving fused norm + SiLU | 1,545 / 1,554 | 914 | 607 | latents identical, frames ≥ 59.7 dB PSNR |
| + VAE channels-last | 1,417 / 1,427 | 919 | 473 | (same check) |
| + SageAttention2 8+8 | 1,324 / 1,468 | 829 | 469 | latent rel. L1 0.044 vs seed floor 0.443 |
| 3 steps | 1,129 / 1,135 | 628 | 476 | see section 5 |
| 2 steps | 918 / 923 | 418 | 477 | see section 5 |

The VAE result came from a profile of the decoder alone (`vae_l40s_eager_prof.json`). Under CUDA autocast `norm` is an
FP32 operation, so the Wan2.1 VAE's RMSNorm (`aura/wan/vae2_1.py:52-55`) returns FP32 at full resolution even for bf16
input, and SiLU, the causal feature cache and the concatenations then all run in FP32. A norm that still computes in FP32
but returns the input dtype, compiled and fused with the following SiLU, takes the decode from 1,042 to 605 ms;
channels-last activations remove cuDNN's layout conversions and take it to 470 ms (`vae_l40s_ladder4.json`). The first
two attempts at this silently did nothing: TorchDynamo's recompile limit (8 per code object) fell back to eager because
about 30 norms share one code object.

### 4.3 L4

| L4 run | chunk p50 | DiT | VAE | result |
|---|---|---|---|---|
| eager, loader fix + bf16 + one-latent-frame VAE decode | 10,117 ms | 6,707 ms | 3,371 ms | `aura_l4_eager_b0_vaeg1.json` |
| compile + VAE changes | 5,018 ms | 3,405 ms | 1,573 ms | `aura_l4_c_vaefuse_cl.json` |

The L4 runs at its 72 W cap with the SM clock at 1,290 MHz median (1,080 MHz minimum). It is five times too slow at 4
steps; the analytic floor says it cannot get there.

## 5. Quality

`results/quality_summary_v1.json`, 12 paired clips:

| configuration | LSE-C | Δ vs released [95% CI] | LSE-D Δ [95% CI] | sharpness Δ [95% CI] |
|---|---|---|---|---|
| released | 4.777 | – | – | – (72.4) |
| + VAE changes | 4.768 | -0.009 [-0.071, +0.054] | +0.018 [-0.024, +0.058] | 0.0 |
| + SageAttention2 | 4.802 | +0.025 [-0.024, +0.079] | -0.004 [-0.036, +0.029] | +1.4 [+0.4, +2.7] |
| 3 steps | 4.892 | +0.115 [-0.219, +0.401] | -0.165 [-0.458, +0.172] | -16.6 [-30.9, -4.3] |
| 2 steps | 4.883 | +0.106 [-0.368, +0.497] | -0.204 [-0.591, +0.258] | -11.5 [-21.4, -3.2] |

Seed floor (released model, same face and voice, seeds 42 vs 1042): LSE-C 0.65, LSE-D 0.692, sharpness 16.1. Every
configuration has the same AV offset (-1 to -2 frames at 25 fps). Reference points: the real video shipped with
`syncnet_python` scores LSE-C 8.336, and 7.887 re-encoded to our 16 fps format.

A first look at single 4 s clips (`syncnet_l4_steps.json`) suggested 2 steps cost 40% of LSE-C (4.744 -> 2.846). That
drop (1.898) is larger than the 0.65 seed spread, so single clips are not a usable gate; the 12-clip paired mean
change (+0.106) is inside it. The 12 clips repeat 6 face/voice pairs with two seeds; per-pair sensitivity and a
predeclared practical margin are still to do. The step count does cost sharpness, in
line with the paper's step ablation for AURA-5B (its Table 3; there is no published ablation for 1.3B).

## 6. Hardware and latency

| setup (paced) | face | late frames, 0.5 s / 1 s buffer | audio complete -> frames, p50 | result |
|---|---|---|---|---|
| 1x L40S | 2 steps | 0 / 0 of 317 | 1.035 s | `engine_l40s_serial_s2_paced.json` |
| 2x L40S (DiT / VAE) | 4 steps | 0 / 0 of 317 | 1.294 s | `engine_l40sx2_2gpu_s4_paced.json` |
| 2x L40S (DiT / VAE), 3 steps | 3 steps | 0 / 0 of 317 | 1.236 s | `engine_l40sx2_2gpu_s3_paced.json` |

Moving the VAE decode to a second CUDA stream on the same GPU does not help (3 steps: 1,104 vs 1,129 ms,
`engine_l40s_stream_s3.json`); the GPU is already saturated.

Moshi and the face together (`bench/colocate.py`):

| layout | Moshi compute p50 / p99 | Moshi late | face late (0.5 s / 1 s) | result |
|---|---|---|---|---|
| Moshi alone, same harness | 32.8 / 33.6 ms | 0 of 300 | – | `colocate_l40s_moshi_solo.json` |
| 2x L40S: DiT on 0; VAE + Moshi on 1; 4 steps | 72.7 / 74.4 ms | 0 of 300 | 11 / 0 of 381 | `colocate_l40sx2_s4.json` |
| 1x L40S: everything; 2 steps | 72.9 / 74.3 ms | 0 of 300 | 357 / 344 of 381 (falls behind) | `colocate_l40s_s2.json` |

## 7. Voice to face

- Moshi's emitted codebook-0 token and the token Mimi gets by re-encoding Moshi's decoded audio agree on 49.2% of
  frames (`moshi_to_face_l40s.json`). kao feeds Moshi's own tokens through `mimi.decode_latent` and skips the encoder.
- A causal feature resampler (`bench/token_features.py`) puts each 25 Hz feature half-way between Mimi frames, so a chunk
  needs at most one 80 ms token beyond its own audio. On the same tokens it differs from AURA's whole-file features by
  relative L1 0.027.
- Live (`bench/live_duplex.py`, 24 s, Moshi on its 80 ms clock, LibriSpeech user for 6 s then silence):

| layout (2x L40S) | face | Moshi late (p99) | tokens -> frames p50 | voice delay for sync, p50 / max | result |
|---|---|---|---|---|---|
| face on GPU 0, Moshi alone on GPU 1 | 2 steps | 0 of 299 (35.4 ms) | 0.887 s | 1.880 / 2.031 s | `live_duplex_l40sx2_face0_s2.json` |
| DiT on 0, VAE + Moshi on 1 | 4 steps | 44 of 299 (81.5 ms) | 3.861 s | 4.884 / 6.157 s | `live_duplex_l40sx2_s4.json` |

The second layout passed the offline co-location test but not the live one. The recommended layout gives Moshi its own
GPU. Full 4-step quality with Moshi would need three GPUs; a 3x L40S live run (DiT | VAE | Moshi, 4 steps,
ref_sample_3) later ran with Moshi 0/374 late and voice delay needed p50 2.289 / max 2.316 s
(`live_duplex_l40sx3_s4_sample3.json`).

## 8. Naturalness

- **Listening.** AURA-1.3B has no input for the user. With speech / silence / speech input
  (`idle_face_l40s_s1.json`, `idle_face_l40s_s2.json`, 2 faces x 2 seeds), mouth-region motion during silence is 0.36-0.57
  of its level during speech and whole-frame motion 0.44-0.62: the face goes quiet, it does not react.
- **Timing.** Keeping lips in sync delays Moshi's voice by about 2 s, on top of Moshi's own reply timing. Human turn gaps
  in conversation are a few hundred milliseconds (Stivers et al. 2009, PNAS; exact values to re-check before publication).
  This is the largest cost of the cascade and it is set by AURA's 1 s training chunk, not by compute.

## 9. Negative results

| tried | result | file |
|---|---|---|
| FP8 W8A8 rowwise linears (`torch._scaled_mm`) | DiT 829 -> 1,366 ms (slower), latent rel. L1 0.153 | `aura_l40s_sg_b1_sage_fp8.json`, `quality_l40s_fp8_linear.json` |
| float32 RoPE under compile | no gain (2,102 vs 2,098 ms), not exact | `aura_l40s_b0_compile_rope32.json` |
| `cudnn.benchmark` for the VAE | no gain, identical | `aura_l40s_b0_cudnnbench.json` |
| VAE on a second stream of the same GPU | 1,104 vs 1,129 ms | `engine_l40s_stream_s3.json` |
| one-latent-frame VAE decode | 12% slower (memory 12.74 -> 6.33 GiB) | `vae_l40s.json` |
| Moshi + face on one L40S | face falls behind | `colocate_l40s_s2.json` |

## 10. Cost

Modal, 27-28 Nov 2026: about $7.5 for all kao runs (L4, L40S, 2x L40S, CPU prep, metrics), from `modal billing report`.
Volumes: weights 33 GB (`kao-hf`).

## 11. Reproduce

```
modal run bench/modal_app.py --prep                       # cache AURA, Wan VAE + umT5, Mimi (CPU)
modal run bench/modal_app.py --prep-moshi                 # cache Moshi (CPU)
modal run bench/modal_sage.py --cmd "python bench/aura_bench.py --image media/ref_sample_1.png --audio media/clip1.wav \
    --t5 preencode --compile --patches bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention,steps2 \
    --chunks 20 --warmup-chunks 6 --tag l40s_sg_b2_steps2"
modal run bench/modal_sage.py --gpu L40S:2 --cmd "python bench/live_duplex.py --steps 2 --vae-device cuda:0 \
    --moshi-device cuda:1 --seconds 24 --tag l40sx2_face0_s2"
```

## Credits

AURA (Cohen, Dufour, Royer, Newson, Pérez; Kyutai), Moshi and Mimi (Kyutai), Wan2.1 (Alibaba), SageAttention (Tsinghua),
syncnet_python (Chung and Zisserman), LibriSpeech (Panayotov et al.).
