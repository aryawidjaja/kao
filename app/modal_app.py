"""Serve the kao web app (app/server.py) on Modal with three L40S: AURA DiT on GPU 0, AURA VAE + JPEG on GPU 1,
Moshi alone on GPU 2.

    KAO_TOKEN=secret modal serve app/modal_app.py      # live while the command runs; ./start.sh does this
    KAO_CHUNK=base ...                                  # 1 s chunks as released (default fpb2w2 = 0.5 s chunks)

The image is the same definition as bench/modal_sage.py (CUDA 12.8 devel, torch 2.8.0, AURA at the pinned commit,
SageAttention 2.2.0 built for sm_89), step for step, so Modal reuses its cached layers instead of rebuilding.
It is repeated here rather than imported because the container imports this file on its own, without bench/ on
the path. Weights (AURA, Wan2.1 VAE/umT5, Moshi) come from the kao-hf Volume with HF_HUB_OFFLINE=1.

Cost guards: one container at most; the GPU scales to zero 120 s after the last request (the page pings
/api/health once a minute while it is open and visible); each request is capped at 30 min, one call at 10 min
(app/server.py MAX_CALL_S); `modal serve` exiting stops the app.
"""
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
PORT = 8998
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"
SAGE_TAG = "v2.2.0"
# GPU layout. "L40S:3" (default): DiT cuda:0 | VAE + video encode cuda:1 | Moshi cuda:2.
# "H100:2": DiT + VAE on cuda:0 (VAE on a side stream, as bench/engine.py "stream": results/engine_h100_stream_s4_fpb2w2_paced.json)
# | Moshi cuda:1. "H100": all three on one H100. H100 only with Arya's explicit yes (CLAUDE.md, at most 2 h per week): KAO_BIG_GPU_OK=1.
GPU = os.environ.get("KAO_GPU", "L40S:3")
LAYOUTS = {"L40S:3": ["--face-device", "cuda:0", "--vae-device", "cuda:1", "--moshi-device", "cuda:2"],
           "H100:2": ["--face-device", "cuda:0", "--vae-device", "cuda:0", "--moshi-device", "cuda:1"],
           # everything on one H100 (separate processes time-share the GPU): is one GPU per call enough?
           "H100": ["--face-device", "cuda:0", "--vae-device", "cuda:0", "--moshi-device", "cuda:0"]}
assert GPU in LAYOUTS, f"KAO_GPU must be one of {list(LAYOUTS)}"
assert not GPU.startswith("H100") or os.environ.get("KAO_BIG_GPU_OK") == "1" or not modal.is_local(), \
    "H100 needs KAO_BIG_GPU_OK=1 (owner approval)"
SAGE_ARCH = "9.0" if GPU.startswith("H100") else "8.9"  # one arch per build (bench/modal_sage.py: 8.9;9.0 fails)

# --- identical to bench/modal_sage.py (keep in sync) ---
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "triton", "packaging", "wheel", "setuptools", "ninja")
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .run_commands(
        f"git clone --depth 1 --branch {SAGE_TAG} https://github.com/thu-ml/SageAttention.git /opt/sage",
        f"cd /opt/sage && git rev-parse HEAD && TORCH_CUDA_ARCH_LIST={SAGE_ARCH} MAX_JOBS=8 "
        "pip install . --no-build-isolation",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT, "KAO_SAGE_TAG": SAGE_TAG})
)
# --- end of the shared definition ---
# Opus voice on the websocket (app/server.py Opus): PyAV wheel with libopus, checked 2026-11-29 (encode 3.5 KB/s)
image = image.pip_install("av==19.0.2", extra_options="--only-binary=av")
# LiveKit transport (app/lk_bridge.py): the rtc SDK and PyJWT for tokens. NOT livekit-api (needs aiohttp >= 3.14.3,
# which broke websockets behind Modal's proxy, 2026-12-01).
image = image.pip_install("livekit==1.2.1", "pyjwt==2.10.1")
for d in ("app", "bench", "media"):
    image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])


def _git() -> str:
    if os.environ.get("KAO_GIT"):  # set by scripts/h264_ab.sh, which serves a frozen copy outside the repo
        return os.environ["KAO_GIT"]
    try:
        h = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True).stdout.strip() or "none"
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "app", "bench"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


app = modal.App("kao-app", image=image)
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=False)
settings = modal.Secret.from_dict({"KAO_TOKEN": os.environ.get("KAO_TOKEN", ""),
                                   "KAO_CHUNK": os.environ.get("KAO_CHUNK", "fpb2w2"), "KAO_GPU": GPU,
                                   # portrait the face is animated from (a path under media/, uploaded with the app)
                                   "KAO_IMAGE": os.environ.get("KAO_IMAGE", "media/ref_sample_3.png"),
                                   # Moshi voice: moshiko (male, default) or kyutai/moshika-pytorch-bf16 (female)
                                   "KAO_MOSHI_REPO": os.environ.get("KAO_MOSHI_REPO", "kyutai/moshiko-pytorch-bf16"),
                                   "KAO_STEPS": os.environ.get("KAO_STEPS", "2"),  # 2 = fast default (docs/research/steps2_quality.md); 4 = quality
                                   # H100: no SageAttention. Its sm90 kernel turns the face into NaN / grey noise after
                                   # the first chunk (results/diag_20261202_0007 vs _0013, frames looked at).
                                   "KAO_PATCHES": os.environ.get("KAO_PATCHES") or (
                                       "bf16_linear,vae_fuse_norm_silu,vae_channels_last" if GPU.startswith("H100") else ""),
                                   "KAO_GIT": os.environ.get("KAO_GIT")
                                   or (_git() if modal.is_local() else "unknown")})


@app.function(gpu=GPU, volumes={"/cache": hf_cache}, secrets=[settings, modal.Secret.from_name("kao-livekit")],
              cpu=8, memory=48 * 1024,
              timeout=30 * 60, scaledown_window=120, max_containers=1)
@modal.concurrent(max_inputs=8)
@modal.web_server(PORT, startup_timeout=900)
def serve():
    env = dict(os.environ, HF_HUB_OFFLINE="1",
               KAO_MACHINE=f"Modal {GPU} (cuda 12.8 devel + sageattention {SAGE_TAG} sm{SAGE_ARCH.replace('.', '')})")
    cmd = ["python", "-m", "app.server", "--host", "0.0.0.0", "--port", str(PORT),
           "--chunk", os.environ.get("KAO_CHUNK") or "fpb2w2", "--steps", os.environ.get("KAO_STEPS") or "2",
           "--image", os.environ.get("KAO_IMAGE") or "media/ref_sample_3.png"] + LAYOUTS[GPU]
    subprocess.Popen(cmd, cwd=REMOTE, env=env)
