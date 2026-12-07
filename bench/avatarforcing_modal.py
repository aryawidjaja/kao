"""Modal app "kao-avatarforcing": AvatarForcing (KlingAIResearch/AvatarForcing, arXiv 2603.14331) on an L40S.

AvatarForcing's code is cloned into the image at a pinned commit and imported at run time; kao does not copy it (its
LICENSE.txt is Tencent's RollingForcing text: academic use only, no commercial or production use). Its weights
(lycui/AvatarForcing model.pt, no licence tag on the model card) and wav2vec2-base-960h are downloaded into the Modal
Volume 'kao-hf' and never leave Modal. Wan2.1-T2V-1.3B's VAE and umT5 files are already in that Volume (bench/modal_app.py).

The environment follows the repo's environment.yml pins (torch 2.5.1+cu121, flash-attn 2.7.1.post4, transformers 4.49.0,
diffusers 0.35.2, peft 0.17.1) except Python 3.11 instead of 3.10 (Modal's image builder needs >= 3.11) and no decord
(only the training dataset uses it; bench/avatarforcing_bench.py stubs the import).

Usage (from the repo root):
  .venv/bin/modal run bench/avatarforcing_modal.py --prep                      # CPU only: weights into the Volume
  .venv/bin/modal run bench/avatarforcing_modal.py --cmd "python bench/avatarforcing_bench.py speed ..."
Only small files come back: results/avatarforcing_*.json, figures/avatarforcing_*.png. Generated clips stay on the
'kao-work' Volume under /work/af_qset (SyncNet reads them there through bench/modal_metrics.py).
"""

import io
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
AF_DIR = "/opt/AvatarForcing"
AF_COMMIT = "63b73e6c0f7bb42180ca6d7e1bf11c1de1a80b39"  # main on 2026-05-09 (last push), cloned 2026-12-04
AF_HF_REV = "e2448919a7b535c29f34e07892884ae1a43c6ace"  # lycui/AvatarForcing, lastModified 2026-03-26
W2V_HF_REV = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"  # facebook/wav2vec2-base-960h (Apache-2.0)
FA_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.1.post4/"
            "flash_attn-2.7.1.post4+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "torchaudio==2.5.1",
                 index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(FA_WHEEL)
    .pip_install("transformers==4.49.0", "tokenizers==0.21.4", "diffusers==0.35.2", "peft==0.17.1",
                 "accelerate==1.11.0", "omegaconf==2.3.0", "einops==0.8.1", "easydict==1.13", "ftfy==6.3.1",
                 "regex==2025.10.23", "sentencepiece==0.2.1", "safetensors==0.6.2", "huggingface-hub==0.34.0",
                 "numpy==2.2.6", "scipy==1.15.3", "pandas==2.3.3", "pillow==11.3.0", "soundfile==0.13.1",
                 "imageio==2.37.0", "imageio-ffmpeg==0.6.0", "av==13.1.0", "lmdb==1.7.5",
                 "opencv-python-headless==4.11.0.86", "tqdm==4.67.1", "protobuf==6.33.0")
    .run_commands(f"git clone https://github.com/KlingAIResearch/AvatarForcing {AF_DIR}",
                  f"git -C {AF_DIR} checkout {AF_COMMIT}")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AF_DIR": AF_DIR, "KAO_AF_COMMIT": AF_COMMIT,
          "KAO_AF_HF_REV": AF_HF_REV, "KAO_W2V_HF_REV": W2V_HF_REV, "KAO_ROOT": REMOTE})
)
for d in ("bench", "media"):
    image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])

app = modal.App("kao-avatarforcing", image=image)
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=False)
work_vol = modal.Volume.from_name("kao-work", create_if_missing=False)


@app.function(volumes={"/cache": hf_cache}, timeout=30 * 60, cpu=4, memory=8 * 1024)
def prep_remote() -> str:
    """Download only the files AvatarForcing's inference loads: model.pt (DMD stage, inference.py:79) and wav2vec2."""
    from huggingface_hub import snapshot_download

    out = []
    p = snapshot_download("lycui/AvatarForcing", revision=AF_HF_REV, allow_patterns=["model.pt", "README.md"])
    out.append(p)
    p = snapshot_download("facebook/wav2vec2-base-960h", revision=W2V_HF_REV,
                          allow_patterns=["config.json", "preprocessor_config.json", "feature_extractor_config.json",
                                          "model.safetensors", "vocab.json", "tokenizer_config.json",
                                          "special_tokens_map.json", "README.md"])
    out.append(p)
    hf_cache.commit()
    out.append(subprocess.run(["du", "-sh", "/cache/hf/hub"], capture_output=True, text=True).stdout)
    return "\n".join(out)


@app.function(gpu="L40S", volumes={"/cache": hf_cache, "/work": work_vol}, timeout=40 * 60, cpu=8,
              memory=48 * 1024)
def run_remote(cmd: str, git: str, machine: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE=machine, KAO_GIT=git, HF_HUB_OFFLINE="1")
    for d in ("results", "figures"):
        os.makedirs(f"{REMOTE}/{d}", exist_ok=True)
    rc = subprocess.run(["bash", "-c", cmd], cwd=REMOTE, env=env).returncode
    work_vol.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for pat in ("results/avatarforcing_*.json", "figures/avatarforcing_*.png"):
            for p in Path(REMOTE).glob(pat):
                if p.is_file() and p.stat().st_size < 3_000_000:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
        t.addfile(tarfile.TarInfo(f"rc_{rc}"))
    return buf.getvalue()


def _git() -> str:
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    git = git.stdout.strip() or "none"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "bench", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    return git + ("-dirty" if dirty else "")


@app.local_entrypoint()
def main(cmd: str = "", prep: bool = False):
    if prep:
        print(prep_remote.remote())
        return
    assert cmd, "pass --cmd"
    data = run_remote.remote(cmd, _git(), "Modal L40S")
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        names = t.getnames()
        t.extractall(ROOT, members=[m for m in t.getmembers() if not m.name.startswith("rc_")], filter="data")
    print("pulled:", [n for n in names if not n.startswith("rc_")])
    rc = int([n for n in names if n.startswith("rc_")][0][3:])
    print("remote exit", rc)
    assert rc == 0, f"remote command failed with exit {rc}"
