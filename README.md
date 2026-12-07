<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="kao: a real-time face for a full-duplex voice" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT licence"></a>
  <a href="https://github.com/kyutai-labs/moshi"><img src="https://img.shields.io/badge/voice-kyutai--labs%2Fmoshi-555555.svg" alt="kyutai-labs/moshi"></a>
  <a href="https://github.com/kyutai-labs/aura"><img src="https://img.shields.io/badge/face-kyutai--labs%2Faura-555555.svg" alt="kyutai-labs/aura"></a>
  <a href="https://huggingface.co/kyutai/AURA-1.3B"><img src="https://img.shields.io/badge/AURA%20weights-CC%20BY--NC%204.0-555555.svg" alt="AURA weights: CC BY-NC 4.0"></a>
</p>

# kao

*kao* (顔) is Japanese for "face". Moshi is the voice; kao is the face.

kao gives [Moshi](https://github.com/kyutai-labs/moshi), Kyutai's full-duplex speech model, a talking face rendered live by [AURA-1.3B](https://github.com/kyutai-labs/aura), Kyutai's streaming audio-driven avatar. It measures where each millisecond of a face chunk goes on rented GPUs (Modal L4, L40S and H100), changes one thing at a time to make the face real time, checks every change against the released model on matched inputs, and serves the result as a web app you can talk to. Every number below comes from a script in this repository and a JSON file in [`results/`](results/) that records the GPU, driver, package versions, git hash, command, seed and exact resolution.

AURA's code and weights are not copied or re-hosted here. The AURA package is installed at a pinned commit inside the GPU container and changed only at runtime ([Credits and licences](#credits-and-licences)).

**In short** (AURA-1.3B at 576x576, 16 fps; the served face uses 0.5 s chunks of 8 frames and 2 denoising steps):

- **Voice and face on one H100.** Moshi and the face share one H100 80GB. In a live call Moshi took 20.3 ms p50 and 44.3 ms p99 per 80 ms frame with none of 375 frames late, while each 0.5 s face chunk took 130 ms to denoise and 154 ms to decode ([`chrome_s2_20261202_0119_H1.json`](results/chrome_s2_20261202_0119_H1.json)).
- **The face is ready 0.77 s after its voice starts** (p50; max 0.81 s): 0.5 s of that is waiting for the chunk's own audio. With AURA's released 1 s chunks on two L40S the same measure was 2.13 s ([`app_smoke_20261128.json`](results/app_smoke_20261128.json)).
- **The caller hears the voice about 1.5 to 2 s late.** To show every face frame on time, a Chrome caller in Jakarta needed the voice held by 0.75 s at p50 and about 1.0 s at p95; the page's adaptive hold ended three calls at 1.48, 2.16 and 1.81 s.
- **3.5x faster on one L40S.** As released, AURA-1.3B takes 3,253 ms to make 1 s of video on an L40S. Runtime changes that keep the output identical or within seed noise bring it to 1,324 ms, and 2 denoising steps to 918 ms ([`aura_l40s_sg_b2_steps2.json`](results/aura_l40s_sg_b2_steps2.json)).
- **The faster face costs lip-sync and sharpness.** On 12 paired clips the served setup (0.5 s chunks, 2 steps) scores SyncNet LSE-C 4.161 against 4.777 for AURA as released (-0.616 [95% CI -1.082, -0.200]; seed floor 0.65). Within the served setup, 2 steps instead of 4 lowers the sharpness proxy by 13.5% (twice the seed floor) and mouth motion by about a fifth, while LSE-C does not drop (+0.44 [+0.20, +0.68]).
- **On 100 AURA-Dataset clips the served face loses 0.24 LSE-C** against AURA's released settings (4.183 vs 4.426, paired 95% CI [-0.357, -0.128]). On Full-Duplex-Bench v1, kao's voice (stock Moshi) takes the turn in 88.5% of interruptions and starts replying 1.25 s after the caller stops, with Kyutai's 3 s silence harness ([Standard benchmarks](#standard-benchmarks)).
- **H.264 keeps the voice on time on a slow link.** At 600 kbit/s, JPEG face frames pushed voice lag to 5.50 s and dropped 168 of 389 frames; H.264 at 371 kbit/s kept it at 0.48 s or less with no drops.
- **No L4.** AURA-1.3B as released does not load on a 24 GB L4; with every change it takes 5,018 ms per 1 s chunk, and its analytic floor at 100% of peak is 1,244 ms.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/arch_dark.svg">
    <img src="figures/arch_light.svg" alt="The served pipeline on one H100: Moshi, audio features, AURA DiT, Wan2.1 VAE, browser" width="100%">
  </picture>
</p>

Moshi emits one codebook-0 audio token every 80 ms. AURA-1.3B's audio features are exactly Mimi's dequantised codebook 0 (`aura/audio.py:11-30`), so kao feeds Moshi's own tokens to the face through `mimi.decode_latent`, a table lookup, and never re-encodes Moshi's audio. Re-encoding would change the token on half the frames (49.2% agreement, [`moshi_to_face_l40s.json`](results/moshi_to_face_l40s.json)). A causal 12.5 to 25 Hz resampler lets a chunk start as soon as its audio tokens exist; its features differ from AURA's whole-file features by a relative L1 of 0.027. The browser plays Moshi's voice late by a delay D and shows face frame *k* at the voice clock plus *k*/16 s, so lips and voice line up.

## Results

### Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/speed_dark.png">
    <img src="figures/speed_light.png" alt="Compute time per second of video, by GPU and configuration" width="100%">
  </picture>
</p>

Compute time per second of video for the face alone: the steady-chunk p50 divided by the chunk length, so anything right of 1 falls behind. Sources: `results/aura_l4_*`, `aura_l40s_*`, `engine_h100_nosage_s{4,2}_fpb2w2.json`; [`scripts/make_readme_figures.py`](scripts/make_readme_figures.py). The last row ran on an H200: Modal served it for an H100 request, and the file records it.

One change at a time on one L40S (1 s chunks, `ref_sample_1` + LibriSpeech `clip1`, 20 timed chunks after warm-up):

| configuration (cumulative) | chunk p50 / max | DiT | VAE decode | peak memory | output vs released (matched input) | result file |
|---|---|---|---|---|---|---|
| as released, eager | 3,253 / 3,269 ms | 2,057 ms | 1,037 ms | 32.3 GiB | | `aura_l40s_eager_asreleased.json` |
| + bf16 weight copies, umT5 pre-encode, `torch.compile` | 2,098 / 2,126 ms | 906 ms | 1,034 ms | 18.8 GiB | bf16 weights bit-identical | `aura_l40s_b0_compile.json` |
| + VAE: dtype-preserving fused norm + SiLU | 1,545 / 1,554 ms | 914 ms | 607 ms | 14.3 GiB | latents identical; frames PSNR ≥ 59.7 dB | `aura_l40s_c_vaefuse.json` |
| + VAE: channels-last | 1,417 / 1,427 ms | 919 ms | 473 ms | 14.3 GiB | (same check, both VAE changes) | `aura_l40s_c_vaefuse_cl.json` |
| + SageAttention2 (INT8 QK, FP8 PV) | 1,324 / 1,468 ms | 829 ms | 469 ms | 14.3 GiB | latent rel. L1 0.044 (seed floor 0.443) | `aura_l40s_sg_b1_sage.json` |
| 3 denoising steps (1000, 498, 255) | 1,129 / 1,135 ms | 628 ms | 476 ms | | see quality | `aura_l40s_sg_b2_steps3.json` |
| **2 denoising steps (1000, 255)** | **918 / 923 ms** | 418 ms | 477 ms | | see quality | `aura_l40s_sg_b2_steps2.json` |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/ladder_dark.png">
    <img src="figures/ladder_light.png" alt="L40S steady chunk time per configuration, split into DiT, VAE decode and other" width="100%">
  </picture>
</p>

On H100 80GB, 0.5 s chunks, no SageAttention, face alone: 329.1 ms per chunk at 4 steps (max 342.8; [`engine_h100_nosage_s4_fpb2w2.json`](results/engine_h100_nosage_s4_fpb2w2.json)). At 2 steps the same benchmark gave 202.1 ms (max 213.4) on the H200 noted above.

What each change does:

- **bf16 weight copies.** The checkpoint is FP32 (1.585B parameters). Under bf16 autocast with `requires_grad=False`, PyTorch re-casts every Linear weight on every call (`aten/src/ATen/autocast_mode.cpp:124-127`, torch v2.8.0). Casting once is bit-identical and saves 2.9 GiB; on the L40S it saved only 3% of DiT time.
- **umT5 pre-encode.** The 11.4 GB text encoder runs once per prompt and stays on the GPU. AURA's loader builds it in FP32 directly on the GPU (`aura/wan/t5.py:442-446`), a ~22.7 GB transient that alone fails on a 24 GB L4. kao builds it on the CPU, encodes the prompt on the GPU and frees it; the prompt embedding is bit-identical.
- **`torch.compile`** (AURA's own `--compile`) halves the DiT time, mostly by fusing the float64 RoPE and other small elementwise work.
- **The VAE took a third of the chunk.** Under CUDA autocast `norm` runs in FP32, so the Wan2.1 VAE's RMSNorm returns FP32 maps at full resolution, and SiLU, the causal cache and the concatenations then all run in FP32. A norm that computes in FP32 but returns the input dtype, fused with the following SiLU, plus channels-last activations, take the decode from 1,042 to 470 ms ([`vae_l40s_ladder4.json`](results/vae_l40s_ladder4.json)). The first attempt silently did nothing: TorchDynamo's recompile limit (8 per code object) fell back to eager because about 30 norms share one code object.
- **SageAttention2** speeds up self-attention on the L40S (sm89). It is off on H100: see [What did not work](#what-did-not-work).
- **Fewer steps.** AURA's student was trained at timesteps (1000, 745, 498, 255) with the cache read at 255. kao keeps 255 last and drops intermediate steps, so the cache stays at the noise level it was trained on.
- **0.5 s chunks.** AURA denoises 4 latent frames (1 s) jointly, so a chunk cannot start before its whole second of audio exists. Running it at 2 latent frames per chunk with a KV window of 2 needs no retraining and halves that wait.

### How far the face runs behind its voice

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/lag_dark.png">
    <img src="figures/lag_light.png" alt="Server-side face lag per app configuration" width="100%">
  </picture>
</p>

D is the time from the start of a chunk's audio to its frames being ready on the server, over steady chunks of a live app call. It is the shortest voice delay that keeps the lips in sync with a perfect network. Sources: `app_smoke_20261128.json`, `app_smoke_20261128_1722_fpb2w2.json`, `ab_20261202_0026_F1.json`, `chrome_s2_20261202_0119_{H1,chrome_ws1}.json`.

| live app | chunk | steps | server D p50 / max | Moshi frames late | result file |
|---|---|---|---|---|---|
| 2x L40S (face 0, Moshi 1) | 1 s | 2 | 2.133 / 2.420 s | 0 of 250 | `app_smoke_20261128.json` |
| 3x L40S (DiT, VAE, Moshi) | 0.5 s | 4 | 1.169 / 1.476 s | 0 of 250 | `app_smoke_20261128_1722_fpb2w2.json` |
| 1x H100, everything | 0.5 s | 4 | 0.929 / 1.007 s | 0 of 312 | `ab_20261202_0026_F1.json` |
| **1x H100, everything** | **0.5 s** | **2** | **0.767 / 0.812 s** | **0 of 375** | `chrome_s2_20261202_0119_H1.json` |

What a caller sees adds the network. Three Chrome calls from Jakarta to one H100 (2 steps, websocket, H.264 face, Opus voice; fake microphone playing a LibriSpeech clip):

| call | face frames late | delay needed p50 / p95 / max | page's voice delay at the end | Moshi frames late | result file |
|---|---|---|---|---|---|
| 2 Dec, call 1 | 0 of 477 | 0.746 / 0.971 / 1.131 s | 1.481 s | 0 of 381 | `chrome_s2_20261202_0119_chrome_ws1.json` |
| 2 Dec, call 2 | 6 of 469 | 0.755 / 1.036 / 1.810 s | 2.160 s | 0 of 381 | `chrome_s2_20261202_0119_chrome_ws2.json` |
| 4 Dec | 11 of 637 | 0.737 / 1.014 / 1.613 s | 1.813 s | 0 of 519 | `chrome_s2_20261204_1903_chrome_ws1.json` |

The page grows its delay at once when a frame comes in late and shrinks it only after enough history, so one slow frame keeps the voice later than the p95 need for the rest of a short call. A replay of 12 recorded calls ([`delay_policy_replay2.json`](results/delay_policy_replay2.json)) showed that starting the shrink after 5 s of history instead of 20 s lowers the mean hold from 2.10 to 1.61 s on calls without a network stall, with no late frames. That rule is in the page; it has not yet been measured in a valid live call.

### Quality

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/steps_dark.png">
    <img src="figures/steps_light.png" alt="Paired change from 4 to 2 denoising steps, in units of the seed floor" width="100%">
  </picture>
</p>

2 vs 4 steps in the served configuration (0.5 s chunks, no SageAttention), 3 portraits x 2 LibriSpeech voices x 2 seeds = 12 paired clips of 93 frames on one L40S. Each change is divided by its seed floor, the mean absolute difference between two seeds of the 4-step model on the same face and voice, so the shaded band is what resampling alone moves. Raw values and 95% bootstrap CIs are printed on the right. Source: [`quality_l40s_fpb2w2_steps2_summary.json`](results/quality_l40s_fpb2w2_steps2_summary.json).

- **Sharpness** falls 13.5% (-16.5 [-29.2, -8.0] on the proxy, seed floor 8.3). Frame strips show softer skin and teeth.
- **Motion** falls: mean frame change -20% and jitter -22%, with the mouth opening less on the same frames.
- **SyncNet** scores 2 steps slightly higher (LSE-C +0.44, LSE-D -0.37), mostly on seed-1042 clips where 4 steps scored low; the gain is below the seed floor, so it reads as "not worse". SyncNet does not measure how wide the mouth opens.
- **Distance to 4 steps** with the same seed is smaller than between two seeds of 4 steps (latent rel. L1 0.257 vs 0.313; PSNR 27.7 vs 25.5 dB).

4 steps remains available (`KAO_STEPS=4`); on one H100 it is also real time.

The runtime changes themselves were checked on the released 1 s chunks ([`quality_summary_v1.json`](results/quality_summary_v1.json), 12 paired clips, cumulative, L40S):

| configuration | LSE-C | Δ vs released [95% CI] | sharpness proxy | Δ vs released [95% CI] |
|---|---|---|---|---|
| released (bf16 weights, bit-identical) | 4.777 | | 72.4 | |
| + VAE changes | 4.768 | -0.009 [-0.071, +0.054] | 72.4 | 0.0 |
| + SageAttention2 | 4.802 | +0.025 [-0.024, +0.079] | 73.8 | +1.4 [+0.4, +2.7] |
| 3 steps | 4.892 | +0.115 [-0.219, +0.401] | 55.8 | -16.6 [-30.9, -4.3] |
| 2 steps | 4.883 | +0.106 [-0.368, +0.497] | 60.9 | -11.5 [-21.4, -3.2] |

Seed floor of the released model: LSE-C 0.65, sharpness 16.1. For scale, the real talking-head video that ships with `syncnet_python` scores LSE-C 8.336, and 7.887 after re-encoding to our 16 fps format. The sharpness proxy is the variance of the Laplacian over the centre crop, a simpler measure than the paper's face-aligned one.

Halving the chunk costs lip-sync. On the same 12 paired clips and SyncNet settings, LSE-C is 4.777 for AURA as released (1 s chunks, 4 steps), 3.723 for the served 0.5 s-chunk setup at 4 steps (-1.054 [-1.507, -0.639]) and 4.161 at 2 steps (-0.616 [-1.082, -0.200]), with a seed floor of 0.65 ([`syncnet_qset_ref.json`](results/syncnet_qset_ref.json), [`syncnet_qset_fpb2w2_s4.json`](results/syncnet_qset_fpb2w2_s4.json), [`syncnet_qset_fpb2w2_s2.json`](results/syncnet_qset_fpb2w2_s2.json); summary in [`benchmark_scorecard_inputs.json`](results/benchmark_scorecard_inputs.json)). The served setup also differs in compile, bf16 weights and attention backend, so chunk size is the likely cause but not isolated; an earlier 4-clip test pointed the same way (5.153 vs 4.542, [`syncnet_chunks_base.json`](results/syncnet_chunks_base.json), [`syncnet_chunks_fpb2w2.json`](results/syncnet_chunks_fpb2w2.json)). Frame strips look as stable as with 1 s chunks.

### Standard benchmarks

**Face: lip-sync on 100 AURA-Dataset clips.** kao-val-100 is the first 100 ids of the `aura-1.3b` validation split of [kyutai/AURA-Dataset](https://huggingface.co/datasets/kyutai/AURA-Dataset) that have a Hallo3 video. Each clip uses frame 0 of the Hallo3 video as the reference and the dataset's 10 s speech as audio, and generates 157 frames at 16 fps on one L40S ([`bench/modal_f1.py`](bench/modal_f1.py), [`bench/f1_generate.py`](bench/f1_generate.py)). The prompt is AURA's default "a person is talking", as in the app; the dataset recipe uses Hallo3 captions for some clips. SyncNet settings are the same as above; a clip with no face track of 100 frames gets no score. Source: [`f1_syncnet_summary.json`](results/f1_syncnet_summary.json).

| kao-val-100 | clips scored | LSE-C ↑ [95% CI] | LSE-D ↓ | LSE-C vs 1 s / 4 steps, paired |
|---|---|---|---|---|
| real Hallo3 clips with their own audio | 99 | 5.787 [5.547, 6.027] | 8.246 | |
| 1 s chunks, 4 steps (AURA's released settings) | 98 | 4.426 [4.246, 4.607] | 9.952 | |
| 0.5 s chunks, 4 steps | 98 | 3.742 [3.584, 3.895] | 10.422 | -0.684 [-0.808, -0.563] |
| **0.5 s chunks, 2 steps (served)** | 98 | **4.183 [4.001, 4.365]** | **9.987** | **-0.243 [-0.357, -0.128]** |

The real row is the Hallo3 clips with the speech they were recorded with; the generated rows use the dataset's separate speech, so the real row is a ceiling for SyncNet on these faces rather than a matched pair. On 100 clips the 12-clip result holds: halving the chunk costs lip-sync, and at 0.5 s chunks 2 steps scores higher than 4. The served setup loses 0.24 LSE-C against AURA's released settings. All generated rows include kao's runtime changes (compile, bf16 weights, the VAE changes), which were checked above to keep the output identical or within seed noise. A seed floor on this set (config c) and FID, FVD, JEDi, CSIM, warping error and THEval are scripted and not yet run.

**Voice: Full-Duplex-Bench v1.** kao's voice is stock Moshi (`kyutai/moshiko-pytorch-bf16`, the checkpoint's sampling settings), so these rows describe the voice model. The three public v1 subsets (synthetic pause handling, 137 samples; ICC backchannel, 55; synthetic user interruption, 200) ran offline through Mimi and `LMGen` on one L40S at Moshi's 80 ms frame placement ([`bench/v1_fdb.py`](bench/v1_fdb.py)). FDB's own ASR and scoring scripts ran unchanged ([`bench/v1_eval.py`](bench/v1_eval.py)); the GPT-4 relevance rating needs a paid API and is not reported. Two harnesses: the input as given (the FDB paper's), and 3 s of silence before the input with the first 3 s of output dropped (Kyutai's note in arXiv 2606.11167; our approximation of it).

| Moshi on FDB v1 | pause TOR ↓ | backchannel TOR ↓ / freq ↑ / JSD ↓ | interruption TOR ↑ / latency ↓ | source |
|---|---|---|---|---|
| kao, input as given | 1.000 | 0.364 / 0.156 / 0.709 | 0.880 / 0.936 s | [`v1_eval_fdb.json`](results/v1_eval_fdb.json) |
| kao, 3 s silence first | 0.416 | 0.364 / 0.108 / 0.752 | 0.885 / 1.246 s | [`v1_eval_sil3.json`](results/v1_eval_sil3.json) |
| published: Lin et al., arXiv 2503.04721v3 Table III | 0.985 | 1.000 / 0.001 / 0.957 | 1.000 / 0.257 s | |
| published: Kyutai, arXiv 2606.11167 Table 1 | 0.445 | 0.255 / 0.074 / 0.824 | 0.920 / 1.377 s | |

Moshi opens every session by speaking. With the input as given, that greeting falls on the pause and counts as taking the turn; with 3 s of silence first, the results sit near Kyutai's. In the app the caller also waits for the voice hold, so a reply to an interruption is heard about 1.7 to 2.1 s after the caller stops (FDB latency plus the 0.77 to 0.81 s server hold; derived, not measured end to end).

### Getting the face to the browser

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/transport_dark.png">
    <img src="figures/transport_light.png" alt="JPEG vs H.264 face video: bitrate vs SSIM, and voice lag on a 600 kbit/s link" width="100%">
  </picture>
</p>

The first app sent one JPEG per face frame on the same websocket as the voice. At 384 px, JPEG q65 needs 1,556 kbit/s for an SSIM of 0.963; H.264 (x264, zero-latency) reaches 0.967 at 404 kbit/s ([`codec_bitrate_384.json`](results/codec_bitrate_384.json), CPU only). On a link limited to 600 kbit/s the JPEG stream queued the voice behind video: voice lag p95 4.37 s, max 5.50 s, 168 of 389 face frames dropped. With H.264 the same call kept voice lag at p95 0.28 s, max 0.48 s, with no drops ([`ab_20261202_0026_summary.json`](results/ab_20261202_0026_summary.json); one call each, one H100). On a fast link both codecs were fine. H.264 is now the default face codec: x264 encodes a 0.5 s chunk in about 20 ms on the container CPU and Chrome decodes a frame in 3.7 ms p50 with WebCodecs.

## What did not work

- **SageAttention 2.2.0 on H100.** Its sm90 kernel computed wrong attention (relative error 30 to 48 on random tensors, [`sage_sm90_repro.json`](results/sage_sm90_repro.json)), and the face turned to NaN or grey noise after the first chunk. An earlier H100 figure of 276 ms per chunk timed that broken kernel and is retracted. The bug was already reported upstream (thu-ml/SageAttention#288) and is fixed on `main` (relative error 0.038, [`sage_sm90_repro_main.json`](results/sage_sm90_repro_main.json)), but there it saves at most about 10 to 15 ms of a 329 ms chunk (derived from per-call timings), so H100 runs without it.
- **FP8 linear layers** (W8A8 rowwise, `torch._scaled_mm`) made the DiT slower on the L40S (829 to 1,366 ms) and moved the output (latent rel. L1 0.153).
- **Overlapping the VAE with the next chunk on the same L40S** (a second CUDA stream): 1,104 vs 1,129 ms at 3 steps. The GPU is already busy.
- **`cudnn.benchmark`** for the VAE and **cuDNN attention** on H100: no change (323.6 vs 324.0 ms denoise, output bit-identical).
- **Moshi and the face on one L40S.** Moshi keeps its deadline, and the face falls further behind every chunk (3.4 to 9.5 s, [`colocate_l40s_s2.json`](results/colocate_l40s_s2.json)). On two L40S with Moshi sharing a GPU with the VAE, a live run had 44 of 299 Moshi frames late ([`live_duplex_l40sx2_s4.json`](results/live_duplex_l40sx2_s4.json)).
- **0.25 s chunks at inference** degrade within a few seconds (seam ratio 1.68 vs 0.81 at 1 s, faces smear; [`chunk_test_v1.json`](results/chunk_test_v1.json)).
- **Retraining for 0.25 s chunks, a pilot.** 72 LoRA steps from Kyutai's released Stage 1 checkpoint taught the 1-latent student to keep a face with no seams, but it reached LSE-C 3.92 against 4.65 for the 4-latent control on 4 clips and washes out after about 4 s of free running ([`pilot_stage1_summary.json`](results/pilot_stage1_summary.json)). Fixing drift needs the distillation stage, hundreds of H100-hours by our estimate.
- **AvatarForcing** (Kling, Wan2.1-1.3B + LoRA) on one L40S: better lip-sync on the same 12 inputs (LSE-C +0.555 [+0.253, +0.877] vs AURA with streaming audio features), but 3.7x slower than real time at 576x576 and, by the released code's window, a frame waits for about 1.9 s of future audio ([`avatarforcing_compare.json`](results/avatarforcing_compare.json)). Its code and weights also carry conflicting or missing licences.
- **LiveKit (WebRTC) transport.** It connects on networks that drop UDP to cloud hosts, where direct WebRTC from Modal failed. On a calm link its audio jitter buffer (277 to 696 ms) plus the server hold made the voice no earlier than the websocket, and video froze 1 to 3 times per 30 s ([`lkab_20261202_0056_*.json`](results/)). It stays as an option (`?transport=lk`).
- **A listening face.** AURA renders the speaker only. In silence its mouth moves at 0.36 to 0.57 of its speaking motion and it shows no listening behaviour ([`idle_face_l40s_s1.json`](results/idle_face_l40s_s1.json), [`idle_face_l40s_s2.json`](results/idle_face_l40s_s2.json)).

## Talk to it

You need a [Modal](https://modal.com) account. Use headphones: Moshi hears everything your microphone picks up.

```bash
uv venv && uv pip install modal numpy aiohttp pillow
.venv/bin/modal setup
.venv/bin/modal run bench/modal_app.py --prep          # weights into the Modal Volume kao-hf; portraits into media/
.venv/bin/modal run bench/modal_app.py --prep-moshi    # Moshi weights (15.4 GB) into the same Volume

./start.sh                                    # three L40S: DiT | VAE | Moshi (about $5.9 per hour while running)
KAO_GPU=H100 KAO_BIG_GPU_OK=1 ./start.sh      # one H100 for voice and face (about $4 per hour)
./start.sh --mock                             # no GPU, no model: the page with a mock server
```

`start.sh` serves [`app/modal_app.py`](app/modal_app.py), waits for the model to load and compile (a few minutes), and opens the call page. The page shows Moshi's captions, the face, the voice delay as a gauge with the delay each frame needed, late frames, model times and the network round trip, and saves a call log as JSON. Options: `KAO_STEPS=4` for the sharper face, `--chunk base` for AURA's released 1 s chunks, `?video=jpeg` for JPEG frames, `?transport=lk` for LiveKit. The app also needs a Modal secret named `kao-livekit` (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`). Ctrl-C stops everything; the GPUs scale to zero 2 minutes after the page closes and `start.sh` stops after 60 minutes by default.

## Requirements

A [Modal](https://modal.com) account; nothing runs on the local machine except the browser page, summaries and figures. The face needs 48 GB or more: one L40S per stage (three for the default app) or one H100 80GB for voice and face together. AURA-1.3B as released does not fit a 24 GB L4. Tested with Python 3.12, PyTorch 2.8.0 (CUDA 12.8), `moshi` 0.2.13 and AURA at commit `10c885c8e`.

## Reproducing the results

Each result file records the exact command that produced it under `metadata.command`. Examples, from the repository root:

```bash
# one rung of the L40S ladder (aura_l40s_sg_b2_steps2.json)
.venv/bin/modal run bench/modal_sage.py --gpu L40S --cmd "python bench/aura_bench.py --image media/ref_sample_1.png \
  --audio media/clip1.wav --t5 preencode --compile --chunks 20 --warmup-chunks 6 \
  --patches bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention,steps2 --tag l40s_sg_b2_steps2"

# the face engine with 0.5 s chunks on H100, no SageAttention (engine_h100_nosage_s4_fpb2w2.json)
KAO_BIG_GPU_OK=1 KAO_SAGE_ARCH=9.0 .venv/bin/modal run bench/modal_sage.py --gpu H100 --cmd "python bench/engine.py \
  --image media/ref_sample_3.png --audio media/clip1.wav --compile --steps 4 --chunks 20 \
  --patches bf16_linear,vae_fuse_norm_silu,vae_channels_last,fpb2w2 --mode serial --tag h100_nosage_s4_fpb2w2"

# 2 vs 4 steps quality set, SyncNet on each arm's 12 clips, then the paired summary
.venv/bin/modal run bench/modal_sage.py --gpu L40S --cmd "python bench/quality_served_steps.py \
  --tag l40s_fpb2w2_steps2 --out /work/qset_fpb2w2"
.venv/bin/modal run bench/modal_metrics.py --cmd "python bench/syncnet_eval.py --tag qset_fpb2w2_s2 \
  --no_reference --clips /work/qset_fpb2w2/s2/*.mp4"            # and the same for s4
.venv/bin/python scripts/summarize_steps2_served.py

# live app calls (scripted caller + headless Chrome), with a 30 min watchdog
PLAN=chrome KAO_STEPS=2 scripts/h264_ab.sh

# figures (no GPU, no model)
nice -n 10 .venv/bin/python scripts/make_figures.py && nice -n 10 .venv/bin/python scripts/make_readme_figures.py
```

`scripts/h264_ab.sh` serves the app with the GPU layout in `KAO_GPU`, as `start.sh` does, and stops it after 30 minutes at most.

## Repository layout

```
app/       the web app: server (Moshi + face), H.264 face codec, LiveKit bridge, Modal wrapper, mock server,
           scripted test client, browser page
bench/     Modal runners (modal_app.py, modal_sage.py, modal_metrics.py); aura_bench.py (streaming benchmark);
           aura_patches.py (runtime changes, one per name); engine.py (chunk loop, VAE on a side stream or second GPU);
           token_features.py, moshi_to_face.py, live_duplex.py, colocate.py (voice to face); quality_*.py,
           syncnet_eval.py (quality); net_probe*.py (transport probes); avatarforcing_*.py (comparison)
train/     the short-chunk retraining pilot (LoRA on AURA's Stage 1 checkpoint)
scripts/   summaries, figures, live-call harnesses, replay of the page's delay rule, disk check
results/   one JSON per run, with metadata
figures/   README and report figures, light and dark
assets/    banner and logo
```

## Limitations

- kao is a cascade: AURA renders the speaker from Moshi's audio and has no input for the caller, so the face cannot nod or react while listening.
- AURA needs a chunk's audio before rendering it, so even with zero compute the face trails its voice by up to one chunk (0.5 s served). Going lower needs a model trained for shorter chunks.
- The paired quality comparisons use 12 clips from 3 portraits (first frames of Kyutai's AURA sample videos) and 2 LibriSpeech voices, with proxies (sharpness, frame change, seam ratio) and SyncNet. The 100-clip set from AURA-Dataset has SyncNet only so far: FID, FVD, JEDi, CSIM, temporal warping error, face-aligned sharpness and THEval are written ([`bench/f1_metrics.py`](bench/f1_metrics.py), [`bench/f1_theval.py`](bench/f1_theval.py)) but not yet run. AURA's own test clip list is not public, so no number here is a row of the paper's tables. There is no listening test.
- The voice benchmark ran offline on Moshi's 80 ms clock, without the server, network or Opus coding, and without the GPT-4 judge that FDB uses for reply relevance.
- The quality runs fed audio from WAV files; the app feeds Moshi's tokens. The 2-step quality set ran on an L40S, the served face on an H100.
- Live calls are a handful per configuration from one place (Jakarta) to Modal (web proxy in us-east; the container's region cannot be pinned on the plan used). Network conditions changed by the hour; calls with a known network fault are marked invalid in the log and not used.
- All timings are on Modal's L4, L40S, H100 and one H200. Clocks, power caps and neighbours vary; each result file records the GPU telemetry of its run.

## Credits and licences

- **AURA** (AUdio-dRiven streaming Avatar; Cohen, Dufour, Royer, Newson, Pérez; arXiv 2611.26540) is Kyutai's work. Its code is under the Snap Inc. Non-Commercial License and the AURA-1.3B weights under CC BY-NC 4.0. kao installs the code at commit `10c885c8e` inside the GPU container and never ships or re-hosts its code or weights.
- **Moshi** and **Mimi** are Kyutai's work (code MIT / Apache-2.0, weights CC BY 4.0).
- **Wan2.1** (the base of AURA's DiT, its VAE and the umT5 text encoder) is Alibaba's work, Apache-2.0.
- **SageAttention** (Tsinghua, Apache-2.0) and **syncnet_python** (Chung and Zisserman, MIT) are used as published.
- Test speech: LibriSpeech test-clean (Panayotov et al., 2015), CC BY 4.0. Reference portraits: first frames of Kyutai's AURA-1.3B sample videos, used for measurement only and not included in this repository.

kao's own code is MIT licensed. Because it drives non-commercial AURA weights, the system as a whole is for research.

## Citation

```bibtex
@software{aryawijaya2026kao,
  author = {Aryawijaya, Mutaqin},
  title  = {kao: a real-time face for a full-duplex voice, measured on rented GPUs},
  year   = {2026},
  url    = {https://github.com/aryawidjaja/kao}
}
```

Please also cite AURA (arXiv 2611.26540) and Moshi:

```bibtex
@article{defossez2024moshi,
  title   = {Moshi: a speech-text foundation model for real-time dialogue},
  author  = {D{\'e}fossez, Alexandre and Mazar{\'e}, Laurent and Orsini, Manu and Royer, Am{\'e}lie and
             P{\'e}rez, Patrick and J{\'e}gou, Herv{\'e} and Grave, Edouard and Zeghidour, Neil},
  journal = {arXiv preprint arXiv:2410.00037},
  year    = {2024}
}
```
