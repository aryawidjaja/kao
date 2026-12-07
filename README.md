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
</p>

# kao

*kao* (顔) is Japanese for "face".

kao is a live video call with an AI. You speak, it answers with a voice, and a generated face moves its lips with that voice. As on a phone call, both sides can talk at once: you can interrupt it, and it keeps listening while it speaks.

It joins two open models from [Kyutai](https://kyutai.org):
- **[Moshi](https://github.com/kyutai-labs/moshi)**, the voice. It already runs in real time.
- **[AURA-1.3B](https://github.com/kyutai-labs/aura)**, the face. It turns speech and one photo into a talking-head video, but as released it is about 3 times too slow for a live call.

This repository makes the face fast enough, connects it to the voice, and measures what that costs in speed, delay and quality. Every number links to a JSON file in [`results/`](results/). The full tables are in [REPORT.md](REPORT.md).

## Results

| | AURA's settings | kao |
|---|---|---|
| GPU time to make 1 s of face video (one L40S) | 3.25 s | 0.92 s |
| Face ready after its voice starts, live | 2.13 s (1 s chunks) | 0.77 s (0.5 s chunks) |
| Lip-sync score on 100 test clips (higher is better; real videos score 5.79) | 4.43 | 4.18 |

- **Voice and face share one GPU.** On one H100, Moshi used 20 ms of each 80 ms step and missed none of 375 steps in a live call while the face ran beside it ([`chrome_s2_20261202_0119_H1.json`](results/chrome_s2_20261202_0119_H1.json)).
- **The voice has to wait for the face.** The face can only draw a mouth after it has the sound, so the browser holds the voice back until the matching frames arrive. In calls from Jakarta the caller heard the voice 1.5 to 2 s late.
- **Speed cost some quality.** The served face is a little worse at lip-sync (4.18 vs 4.43, [`f1_syncnet_summary.json`](results/f1_syncnet_summary.json)) and about 13% less sharp than with 4 denoising steps.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/speed_dark.png">
    <img src="figures/speed_light.png" alt="GPU time to make one second of face video, by GPU and settings" width="100%">
  </picture>
</p>

Bars left of the dashed line are fast enough for a live call.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/arch_simple_dark.svg">
    <img src="figures/arch_simple_light.svg" alt="The served pipeline on one H100" width="100%">
  </picture>
</p>

1. The browser streams your microphone to Moshi. Every 80 ms, Moshi listens and produces the next 80 ms of its voice.
2. Moshi's audio tokens go straight into the face model. AURA was trained on the same audio codec Moshi speaks in, so nothing has to be re-encoded.
3. The face is made in half-second chunks of 8 frames, compressed as H.264 video and sent to the browser.
4. The browser delays the voice just enough that each face frame arrives in time for its sound.

## What made it faster

Each change was tested on its own and checked against the original model on the same inputs. Times are per 1 s of video on one L40S.

- **Compiled the model** (`torch.compile`) and kept 16-bit copies of the weights: 3.25 s to 2.10 s. Output unchanged.
- **Fixed the video decoder.** It silently ran most of its work in 32-bit floats; keeping it in 16-bit cut decoding from 1.04 s to 0.47 s. Output nearly identical (PSNR ≥ 59.7 dB).
- **Faster attention** ([SageAttention2](https://github.com/thu-ml/SageAttention)): 1.42 s to 1.32 s. The output moved less than it does between two random seeds.
- **2 denoising steps instead of 4:** 1.32 s to 0.92 s. This is where the sharpness loss comes from.
- **Half-second chunks instead of 1 s,** so the face can start sooner. No retraining needed; this is where most of the lip-sync loss comes from.

## What did not work

- **Smaller GPUs.** AURA does not load on a 24 GB L4, and voice plus face cannot keep up together on one L40S.
- **Quarter-second chunks.** Faces smear within seconds. A short retraining test removed the seams but lost lip-sync and still faded after about 4 s. A real fix needs far more GPU time than this project had.
- **8-bit (FP8) weights** made the model slower and changed its output.
- **SageAttention on H100** returned wrong results in the released version. It is fixed upstream, but the gain there is too small to use.
- **A listening face.** AURA only animates a speaker, so the face cannot nod or react while you talk.

The numbers behind each of these are in [REPORT.md](REPORT.md#what-did-not-work).

## Try it

You need a [Modal](https://modal.com) account. The models run on Modal's GPUs, not on your computer. Use headphones: Moshi hears everything your microphone picks up.

```bash
uv venv && uv pip install modal numpy aiohttp pillow
.venv/bin/modal setup
.venv/bin/modal run bench/modal_app.py --prep          # download the face model and portraits
.venv/bin/modal run bench/modal_app.py --prep-moshi    # download Moshi (15 GB)

KAO_GPU=H100 KAO_BIG_GPU_OK=1 ./start.sh      # one H100, about $4 per hour
./start.sh --mock                             # the call page only, no GPU
```

`start.sh` starts the app, waits a few minutes for the models to load, and opens the call page. Ctrl-C stops everything, and the GPU shuts down 2 minutes after the page closes.

## Limitations

- The face cannot react while you speak.
- The voice reaches you 1.5 to 2 s late. Going lower needs a face model trained for shorter chunks.
- Quality is measured with automatic scores (SyncNet lip-sync and a sharpness measure), not by people watching.
- Some planned image-quality scores (FID, FVD) are written but not yet run.

## Repository

```
app/       the web app: server, browser page, Modal launcher
bench/     benchmarks, and the runtime changes to AURA (aura_patches.py)
train/     the short-chunk retraining test
scripts/   summaries and figures
results/   one JSON per run, with GPU, package versions, command and seed
REPORT.md  every table and benchmark, and the commands to reproduce them
```

## Credits and licences

- **AURA** (Cohen, Dufour, Royer, Newson, Pérez; arXiv 2611.26540) is Kyutai's work. Code: Snap Inc. Non-Commercial License. Weights: CC BY-NC 4.0. kao downloads it at commit `10c885c8e` and does not include or re-host it.
- **Moshi** and **Mimi** are Kyutai's work (code MIT / Apache-2.0, weights CC BY 4.0).
- **Wan2.1**, which AURA is built on, is Alibaba's work (Apache-2.0).
- **SageAttention** (Tsinghua, Apache-2.0) and **syncnet_python** (Chung and Zisserman, MIT) are used as published.
- Test speech is from LibriSpeech (CC BY 4.0).

kao's own code is MIT licensed. Because the face weights are non-commercial, the system as a whole is for research only.

## Citation

```bibtex
@software{aryawijaya2026kao,
  author = {Aryawijaya, Mutaqin},
  title  = {kao: a real-time face for a full-duplex voice, measured on rented GPUs},
  year   = {2026},
  url    = {https://github.com/aryawidjaja/kao}
}
```

Please also cite AURA (arXiv 2611.26540) and Moshi (arXiv 2410.00037).
