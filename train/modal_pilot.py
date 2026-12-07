"""Modal app "kao-pilot1" for the short-chunk Stage-1 pilot (docs/research/short_chunk_plan.md, Pilot 1).

Separate from bench/modal_app.py so a running live test or another session is never touched.
- prep (CPU): caches the released Stage 1 checkpoint (kyutai/AURA-1.3B stage1_ode/step-40000_merged.safetensors,
  CC BY-NC 4.0) in the kao-hf Volume and the AURA-Dataset aura-1.3b VALIDATION split (200 teacher ODE trajectories
  with their audio, CC BY-NC 4.0, ~6.3 GB) in kao-work:/pilot1/aura_dataset_val, both at pinned revisions.
  Hallo3 (CC BY-NC-ND 4.0) is not downloaded.
- run (L40S only): runs a command from the kao root, commits the kao-work Volume, returns small outputs
  (results/*.json, figures/*.png, media/generated/*) as a tarball. Weights, data and videos stay on Modal.

Usage (repo root):
  .venv/bin/modal run train/modal_pilot.py --prep
  .venv/bin/modal run train/modal_pilot.py --cmd "python train/pilot_stage1.py selfcheck" --timeout-min 30
  .venv/bin/modal run train/modal_pilot.py --cmd "..." --cmd2 "..." --timeout-min 120   # two L40S in parallel
"""

import io
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"
AURA_HF_REV = "53558287fd7c62d33fc4217f5f4e7b8d2d729526"  # kyutai/AURA-1.3B sha (HF API, 2026-12-04)
DATASET_REV = "ab86d54e9fef200ac661483af275ef9514f7b4a0"  # kyutai/AURA-Dataset sha (HF API, 2026-12-04)
STAGE1 = "stage1_ode/step-40000_merged.safetensors"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    .pip_install("torch==2.8.0", "torchvision==0.23.0")
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT,
          "KAO_DATASET_REV": DATASET_REV, "KAO_AURA_HF_REV": AURA_HF_REV,
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
for d in ("bench", "train", "media"):
    image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])

app = modal.App("kao-pilot1", image=image)
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=False)
work_vol = modal.Volume.from_name("kao-work", create_if_missing=False)


@app.function(volumes={"/cache": hf_cache, "/work": work_vol}, timeout=40 * 60, cpu=4, memory=8 * 1024)
def prep_remote() -> str:
    from huggingface_hub import hf_hub_download, snapshot_download

    p = hf_hub_download("kyutai/AURA-1.3B", STAGE1, revision=AURA_HF_REV)
    hf_cache.commit()
    d = snapshot_download("kyutai/AURA-Dataset", repo_type="dataset", revision=DATASET_REV,
                          allow_patterns=["data/aura-1.3b/validation/*", "README.md"],
                          local_dir="/work/pilot1/aura_dataset_val", max_workers=8)
    work_vol.commit()
    du = subprocess.run(["du", "-sh", "/work/pilot1", p], capture_output=True, text=True).stdout
    n = subprocess.run(f"find {d}/data/aura-1.3b/validation/ode -name '*.safetensors' | wc -l", shell=True,
                       capture_output=True, text=True).stdout
    return f"stage1: {p}\ndataset: {d}\nfiles: {n}\n{du}"


@app.function(gpu="L40S", volumes={"/cache": hf_cache, "/work": work_vol}, timeout=60 * 60, cpu=4,
              memory=32 * 1024)
def run_remote(cmd: str, git: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE="Modal L40S", KAO_GIT=git, HF_HUB_OFFLINE="1")
    for d in ("results", "figures", "media/generated"):
        os.makedirs(f"{REMOTE}/{d}", exist_ok=True)
    rc = subprocess.run(["bash", "-c", cmd], cwd=REMOTE, env=env).returncode
    work_vol.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for d in ("results", "figures", "media/generated"):
            for p in Path(REMOTE, d).glob("*"):
                if p.is_file() and p.stat().st_size < 3_000_000 and p.suffix in {".json", ".png", ".txt"}:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
        t.addfile(tarfile.TarInfo(f"rc_{rc}"))
    return buf.getvalue()


def _git() -> str:
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "bench", "train"],
                           capture_output=True, text=True).stdout.strip()
    return (git.stdout.strip() or "none") + ("-dirty" if dirty else "")


def _extract(data: bytes) -> int:
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        names = t.getnames()
        t.extractall(ROOT, members=[m for m in t.getmembers() if not m.name.startswith("rc_")], filter="data")
    print("pulled:", [n for n in names if not n.startswith("rc_")])
    rcs = [n for n in names if n.startswith("rc_")]
    return int(rcs[0][3:]) if rcs else 0


@app.local_entrypoint()
def main(cmd: str = "", cmd2: str = "", prep: bool = False, timeout_min: int = 60):
    if prep:
        print(prep_remote.remote())
        return
    assert cmd, "pass --cmd"
    assert 1 <= timeout_min <= 180, "timeout_min out of the pilot's range"
    fn = run_remote.with_options(timeout=timeout_min * 60)  # L40S only: the GPU is fixed in the decorator
    calls = [fn.spawn(c, _git()) for c in (cmd, cmd2) if c]
    rcs = [_extract(c.get()) for c in calls]
    print("remote exit", rcs)
    assert all(rc == 0 for rc in rcs), f"remote command failed: {rcs}"
