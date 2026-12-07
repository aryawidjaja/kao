"""Run a kao command on a Modal GPU and copy small outputs back into the repo.

Usage (from the repo root):
  modal run bench/modal_app.py::prep                        # CPU only: cache weights in the Volume, grab reference frames
  modal run bench/modal_app.py --cmd "python bench/aura_bench.py ..."              # L4 (default)
  modal run bench/modal_app.py --cmd "..." --gpu L40S

AURA's code (Snap Inc. Non-Commercial License) is pip-installed into the image at a pinned commit; kao does not copy
it. Weights (AURA-1.3B CC BY-NC 4.0, Wan2.1 VAE + umT5, Mimi) are cached in the Modal Volume 'kao-hf' and never leave
Modal. H100/A100 are refused unless --allow-big is passed (the project caps big-GPU use).
"""

import io
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    .pip_install("torch==2.8.0", "torchvision==0.23.0")  # aura pins torch<2.9 (slow bf16 conv3d in 2.9)
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT})
)
for d in ("bench", "quant", "kernels", "scripts", "media"):
    if (ROOT / d).exists():
        image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])

app = modal.App("kao", image=image)
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=True)

ALLOWED_GPUS = {"L4", "L40S"}
BIG_GPUS = {"H100", "A100", "A100-80GB", "H200"}

# The exact files AURA-1.3B loads (aura/pipeline.py:44-46,60; aura/audio.py:18), nothing else.
WEIGHTS = [
    ("kyutai/AURA-1.3B", ["stage2_dmd/step-6500_ema_merged.safetensors", "assets/*"]),
    ("Wan-AI/Wan2.1-T2V-1.3B", ["Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/*"]),
    ("kyutai/moshiko-pytorch-bf16", ["tokenizer-e351c8d8-checkpoint125.safetensors"]),
]


@app.function(volumes={"/cache": hf_cache}, timeout=45 * 60, cpu=4, memory=8 * 1024)
def prep_remote() -> bytes:
    """Download the weights into the Volume and extract the first frame of each AURA sample video."""
    import os

    import imageio.v3 as iio
    from huggingface_hub import snapshot_download

    for repo, patterns in WEIGHTS:
        path = snapshot_download(repo, allow_patterns=patterns)
        print(repo, "->", path)
    hf_cache.commit()
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as t:
        assets = Path(snapshot_download("kyutai/AURA-1.3B", allow_patterns=["assets/*"])) / "assets"
        for mp4 in sorted(assets.glob("*.mp4")):
            frame = iio.imread(mp4, index=0)
            png = io.BytesIO()
            iio.imwrite(png, frame, extension=".png")
            info = tarfile.TarInfo(f"media/ref_{mp4.stem}.png")
            info.size = png.getbuffer().nbytes
            png.seek(0)
            t.addfile(info, png)
            print(mp4.name, "frame shape", frame.shape)
        du = subprocess.run(["du", "-sh", "/cache/hf"], capture_output=True, text=True).stdout
        print("volume usage:", du, "files:", os.listdir("/cache/hf/hub"))
    return out.getvalue()


@app.function(volumes={"/cache": hf_cache}, timeout=45 * 60, cpu=4, memory=8 * 1024)
def prep_moshi_remote(repo: str = "kyutai/moshiko-pytorch-bf16") -> str:
    """Cache the Moshi (moshiko, bf16) LM weights for Phase 4 coupling runs (15.4 GB; Mimi is already cached)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo)
    hf_cache.commit()
    return path + " | " + subprocess.run(["du", "-sh", "/cache/hf"], capture_output=True, text=True).stdout


@app.function(gpu="L4", volumes={"/cache": hf_cache}, timeout=40 * 60, cpu=4, memory=48 * 1024)
def run_remote(cmd: str, git: str, machine: str) -> bytes:
    return _run(cmd, git, machine)


def _run(cmd: str, git: str, machine: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE=machine, KAO_GIT=git, HF_HUB_OFFLINE="1")
    for d in ("results", "profiles", "media/generated"):
        os.makedirs(f"{REMOTE}/{d}", exist_ok=True)
    rc = subprocess.run(["bash", "-c", cmd], cwd=REMOTE, env=env).returncode
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for d in ("results", "profiles", "media/generated"):
            for p in Path(REMOTE, d).glob("*"):
                if p.is_file() and p.stat().st_size < 3_000_000 and p.suffix in {".json", ".csv", ".txt", ".png", ".mp4"}:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
        t.addfile(tarfile.TarInfo(f"rc_{rc}"))
    return buf.getvalue()


def _git() -> str:
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    git = git.stdout.strip() or "none"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "bench", "quant", "kernels", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    return git + ("-dirty" if dirty else "")


def _extract(data: bytes) -> int:
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        names = t.getnames()
        t.extractall(ROOT, members=[m for m in t.getmembers() if not m.name.startswith("rc_")], filter="data")
    print("pulled:", [n for n in names if not n.startswith("rc_")])
    rcs = [n for n in names if n.startswith("rc_")]
    return int(rcs[0][3:]) if rcs else 0


@app.local_entrypoint()
def main(cmd: str = "", gpu: str = "L4", allow_big: bool = False, prep: bool = False, prep_moshi: bool = False,
         moshi_repo: str = "kyutai/moshiko-pytorch-bf16"):
    if prep:
        _extract(prep_remote.remote())
        return
    if prep_moshi:
        print(prep_moshi_remote.remote(moshi_repo))
        return
    assert cmd, "pass --cmd"
    if gpu in BIG_GPUS:
        assert allow_big, f"{gpu} is capped in this project; pass --allow-big to override"
    else:
        assert gpu in ALLOWED_GPUS, f"unknown GPU {gpu}"
    fn = run_remote if gpu == "L4" else run_remote.with_options(gpu=gpu)
    rc = _extract(fn.remote(cmd, _git(), f"Modal {gpu}"))
    print("remote exit", rc)
    assert rc == 0, f"remote command failed with exit {rc}"
