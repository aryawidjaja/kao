"""Same as bench/modal_app.py, but on NVIDIA's CUDA 12.8 devel image with SageAttention 2.2.0 built for sm_89.

Kept as a separate Modal app so a failed CUDA build can never block the standard runs.
SageAttention README: "CUDA >=12.4 for fp8 support on Ada"; PyPI only has 1.x, so 2.2.0 is built from the git tag
v2.2.0 (eb615cf6cf4d). setup.py honours TORCH_CUDA_ARCH_LIST, so the build needs no GPU.

Usage (from the repo root):
  modal run bench/modal_sage.py --cmd "python bench/aura_bench.py ... --patches bf16_linear,sage_attention"
"""

import io
import subprocess
import tarfile
from pathlib import Path

import os

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"

SAGE_TAG = "v2.2.0"
# One architecture per image: with "8.9;9.0" Sage's setup also compiles its Hopper-only kernel
# (qk_int_sv_f8_cuda_sm90.cu: TMA, mbarrier expect_tx) for sm_89 and ptxas fails. H100 runs: KAO_SAGE_ARCH=9.0.
SAGE_ARCH = os.environ.get("KAO_SAGE_ARCH", "8.9")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .env({"CC": "gcc", "CXX": "g++"})  # torch cpp_extension otherwise looked for clang++ (build log im-1HJAqnEHnDbAjKKlcd6T6B)
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "triton", "packaging", "wheel", "setuptools", "ninja")
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .run_commands(
        f"git clone --depth 1 --branch {SAGE_TAG} https://github.com/thu-ml/SageAttention.git /opt/sage",
        f"cd /opt/sage && git rev-parse HEAD && TORCH_CUDA_ARCH_LIST={SAGE_ARCH} MAX_JOBS=8 "
        "pip install . --no-build-isolation",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT, "KAO_SAGE_TAG": SAGE_TAG,
          "KAO_SAGE_ARCH": SAGE_ARCH})
)
for d in ("bench", "quant", "kernels", "scripts", "media"):
    if (ROOT / d).exists():
        image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])

app = modal.App("kao-sage", image=image)
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=True)


work_vol = modal.Volume.from_name("kao-work", create_if_missing=True)  # generated clips stay on Modal


@app.function(gpu="L40S", volumes={"/cache": hf_cache, "/work": work_vol}, timeout=40 * 60, cpu=8, memory=32 * 1024)
def run_remote(cmd: str, git: str, machine: str) -> bytes:
    out = _run(cmd, git, machine + " (cuda 12.8 devel + sageattention " + SAGE_TAG + ")")
    work_vol.commit()
    return out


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
def main(cmd: str, gpu: str = "L40S"):
    import os

    big = gpu.split(":")[0] in {"H100", "A100"}
    # big GPUs only with Arya's explicit yes (CLAUDE.md: at most 2 h per week): KAO_BIG_GPU_OK=1 on the command line
    assert gpu.split(":")[0] in {"L4", "L40S"} or (big and os.environ.get("KAO_BIG_GPU_OK") == "1"), \
        "only L4/L40S here; H100/A100 need KAO_BIG_GPU_OK=1 (owner approval)"
    fn = run_remote if gpu == "L40S" else run_remote.with_options(gpu=gpu, timeout=(30 if big else 40) * 60)
    rc = _extract(fn.remote(cmd, _git(), f"Modal {gpu}"))
    print("remote exit", rc)
    assert rc == 0, f"remote command failed with exit {rc}"
