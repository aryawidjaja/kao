"""Separate Modal app ("kao-metrics") for evaluation metrics, so a metric image build never blocks the main runs.

Usage (from the repo root):
  .venv/bin/modal run bench/modal_metrics.py --cmd "python bench/syncnet_eval.py --tag l4_first --clips ..."

Image: Joon Son Chung's syncnet_python (MIT) cloned at a pinned commit into /opt/syncnet_python, with the files its
download_model.sh fetches (syncnet_v2.model, example.avi, S3FD sfd_face.pth) downloaded at build time, and the pip
versions from its environment.yml (torch 2.5.1, scenedetect 0.6.7.1, opencv 4.13.0.92, python_speech_features 0.6).
kao's bench/ and media/ (including media/generated/) are mounted; only results/syncnet_*.json comes back.
"""

import io
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
SYNCNET_DIR = "/opt/syncnet_python"
SYNCNET_COMMIT = "907c0b579c2e2d83f0eae1b2ac9e720cde4e5623"  # master on 2026-04-17 ("Modernize codebase", PR #78)
VGG = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data"  # URLs from syncnet_python/download_model.sh

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "wget", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")  # environment.yml pins pytorch 2.5.1 / torchvision 0.20.1
    .pip_install("scenedetect==0.6.7.1", "opencv-python-headless==4.13.0.92", "python_speech_features==0.6",
                 "scipy", "numpy", "tqdm")
    .run_commands(
        f"git clone https://github.com/joonson/syncnet_python {SYNCNET_DIR}",
        f"git -C {SYNCNET_DIR} checkout {SYNCNET_COMMIT}",
        f"mkdir -p {SYNCNET_DIR}/data {SYNCNET_DIR}/detectors/s3fd/weights",
        f"wget -q {VGG}/syncnet_v2.model -O {SYNCNET_DIR}/data/syncnet_v2.model",
        f"wget -q {VGG}/example.avi -O {SYNCNET_DIR}/data/example.avi",
        f"wget -q {VGG}/sfd_face.pth -O {SYNCNET_DIR}/detectors/s3fd/weights/sfd_face.pth",
        f"ls -l {SYNCNET_DIR}/data {SYNCNET_DIR}/detectors/s3fd/weights",
    )
    .env({"PYTHONUNBUFFERED": "1", "KAO_SYNCNET_DIR": SYNCNET_DIR, "KAO_SYNCNET_COMMIT": SYNCNET_COMMIT})
)
for d in ("bench", "media"):
    image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "*-settings.json"])

app = modal.App("kao-metrics", image=image)


work_vol = modal.Volume.from_name("kao-work", create_if_missing=True)  # generated clips stay on Modal


@app.function(gpu="L4", volumes={"/work": work_vol}, timeout=20 * 60, cpu=4, memory=16 * 1024)
def run_remote(cmd: str, git: str, machine: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE=machine, KAO_GIT=git)
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    rc = subprocess.run(["bash", "-c", cmd], cwd=REMOTE, env=env).returncode
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in Path(REMOTE, "results").glob("syncnet_*.json"):
            if p.stat().st_size < 3_000_000:
                t.add(p, arcname=str(p.relative_to(REMOTE)))
        t.addfile(tarfile.TarInfo(f"rc_{rc}"))
    return buf.getvalue()


def _git() -> str:
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    git = git.stdout.strip() or "none"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "bench"],
                           capture_output=True, text=True).stdout.strip()
    return git + ("-dirty" if dirty else "")


@app.local_entrypoint()
def main(cmd: str):
    data = run_remote.remote(cmd, _git(), "Modal L4")
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        names = t.getnames()
        t.extractall(ROOT, members=[m for m in t.getmembers() if not m.name.startswith("rc_")], filter="data")
    print("pulled:", [n for n in names if not n.startswith("rc_")])
    rc = int([n for n in names if n.startswith("rc_")][0][3:])
    print("remote exit", rc)
    assert rc == 0, f"remote command failed with exit {rc}"
