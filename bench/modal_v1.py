"""Modal app "kao-v1": Full-Duplex-Bench v1.0 through kao's Moshi (bench/v1_fdb.py) and FDB's own ASR + evaluation.

Data: the non-gated v1.0 subsets (synthetic pause handling 137, ICC backchannel 55, synthetic user interruption 200)
from the FDB authors' Google Drive folder (v1_v1.5/dataset/README.md), downloaded on Modal into kao-work:/v1/data.
The CANDOR subsets (gated, CANDOR licence, need a sign-up in Arya's name) are not used, so smooth turn-taking is not
run. Interruption relevance needs GPT-4 (paid API): not run; TOR and latency are computed by FDB's code unchanged.

    .venv/bin/modal run bench/modal_v1.py --prep
    .venv/bin/modal run bench/modal_v1.py --infer "fdb,sil3"
    .venv/bin/modal run bench/modal_v1.py --evaluate "fdb,sil3"
"""
import io
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
FDB_COMMIT = "main"  # resolved and recorded at build time
DRIVE = "https://drive.google.com/drive/folders/1DtoxMVO9_Y_nDs2peZtx3pw-U2qYgpd3"
TASKS = "synthetic_pause_handling,icc_backchannel,synthetic_user_interruption"

AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"
# --- identical to bench/modal_sage.py (cached layers are reused; AURA pulls moshi 0.2.13) ---
moshi_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "triton", "packaging", "wheel", "setuptools", "ninja")
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .run_commands(
        "git clone --depth 1 --branch v2.2.0 https://github.com/thu-ml/SageAttention.git /opt/sage",
        "cd /opt/sage && git rev-parse HEAD && TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=8 pip install . --no-build-isolation",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT, "KAO_SAGE_TAG": "v2.2.0",
          "KAO_SAGE_ARCH": "8.9"})
)
# --- end of the shared definition ---
moshi_image = moshi_image.add_local_dir(ROOT / "bench", f"{REMOTE}/bench", ignore=["**/__pycache__", "*-settings.json"])

prep_image = modal.Image.debian_slim(python_version="3.12").apt_install("unzip").pip_install("gdown==5.2.0")
eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install("torch==2.6.0", "torchaudio==2.6.0")
    .pip_install("nemo_toolkit[asr]==2.3.1", "silero-vad==5.1.2", "soundfile", "scipy", "tqdm", "python-dotenv",
                 "openai", "pyarrow<20")  # pyarrow 20+ needs NumPy 2; nemo 2.3.1 pins NumPy 1.x
    .run_commands("git clone https://github.com/DanielLin94144/Full-Duplex-Bench /opt/fdb",
                  "git -C /opt/fdb rev-parse HEAD > /opt/fdb_commit.txt")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/work/v1/hf"})
)
for d in ("bench",):
    eval_image = eval_image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "*-settings.json"])

app = modal.App("kao-v1")
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=False)
work_vol = modal.Volume.from_name("kao-work", create_if_missing=False)


@app.function(image=prep_image, volumes={"/work": work_vol}, timeout=30 * 60, cpu=4)
def prep_remote() -> str:
    import os
    os.makedirs("/work/v1/dl", exist_ok=True)
    r = subprocess.run(f"cd /work/v1/dl && gdown --folder {DRIVE} --remaining-ok", shell=True, capture_output=True,
                       text=True)
    listing = subprocess.run("find /work/v1/dl -maxdepth 3 | head -50; du -sh /work/v1/dl", shell=True,
                             capture_output=True, text=True).stdout
    work_vol.commit()
    return r.stdout[-3000:] + r.stderr[-3000:] + "\n" + listing


@app.function(image=prep_image, volumes={"/work": work_vol}, timeout=20 * 60, cpu=4)
def shell_remote(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    work_vol.commit()
    return r.stdout[-6000:] + r.stderr[-3000:]


def _pack(globs) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for g in globs:
            for p in Path(REMOTE).glob(g):
                if p.is_file() and p.stat().st_size < 3_000_000:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
    return buf.getvalue()


@app.function(image=moshi_image, gpu="L40S", volumes={"/cache": hf_cache, "/work": work_vol}, timeout=60 * 60,
              cpu=8, memory=32 * 1024)
def infer_remote(variant: str, git: str, batch: int, limit: int) -> bytes:
    import os
    env = dict(os.environ, KAO_MACHINE="Modal L40S", KAO_GIT=git, HF_HUB_OFFLINE="1")
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    cmd = (f"python bench/v1_fdb.py --data /work/v1/data/v1_0 --tasks {TASKS} --variant {variant} --batch {batch} "
           f"--out /work/v1/out/{variant} --limit {limit}")
    rc = subprocess.run(["bash", "-c", cmd], cwd=REMOTE, env=env).returncode
    work_vol.commit()
    print("exit", rc)
    return _pack(["results/v1_infer_*.json"])


@app.function(image=eval_image, gpu="L4", volumes={"/work": work_vol}, timeout=60 * 60, cpu=4, memory=16 * 1024)
def eval_remote(variant: str, git: str) -> bytes:
    import os
    env = dict(os.environ, KAO_MACHINE="Modal L4", KAO_GIT=git)
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    rc = subprocess.run(["python", "bench/v1_eval.py", "--root", f"/work/v1/out/{variant}", "--variant", variant],
                        cwd=REMOTE, env=env).returncode
    work_vol.commit()
    print("exit", rc)
    return _pack(["results/v1_eval_*.json"])


def _git() -> str:
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "bench"],
                           capture_output=True, text=True).stdout.strip()
    return (git.stdout.strip() or "none") + ("-dirty" if dirty else "")


def _extract(data: bytes):
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(ROOT, filter="data")
        print("pulled:", t.getnames())


@app.local_entrypoint()
def main(prep: bool = False, shell: str = "", infer: str = "", evaluate: str = "", batch: int = 8, limit: int = 0):
    if prep:
        print(prep_remote.remote())
    if shell:
        print(shell_remote.remote(shell))
    if infer:
        for c in [infer_remote.spawn(v, _git(), batch, limit) for v in infer.split(",")]:
            _extract(c.get())
    if evaluate:
        for c in [eval_remote.spawn(v, _git()) for v in evaluate.split(",")]:
            _extract(c.get())
