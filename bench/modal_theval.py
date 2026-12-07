"""Modal app "kao-theval": THEval (github Newbyl/THEval, Apache-2.0) on the F1 sets (bench/f1_theval.py).
Separate from kao-f1 so its pinned TensorFlow + torch environment can never block the F1 runs.

    .venv/bin/modal run bench/modal_theval.py --sets real,a,b,c,d
"""
import io
import subprocess
import tarfile
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"

# THEval: its own pinned environment (requirements.txt + install.sh: torch 2.6.0 --no-deps) and external models.
theval_image = (
    modal.Image.debian_slim(python_version="3.11")  # 3.10 is no longer offered by Modal
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "wget")
    .run_commands("git clone https://github.com/Newbyl/THEval /opt/theval",
                  "git -C /opt/theval rev-parse HEAD > /opt/theval_commit.txt")
    .run_commands("cd /opt/theval && pip install -r requirements.txt",
                  "pip install --no-deps torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0",
                  "pip install --no-deps nvidia-cusparselt-cu12==0.6.2",
                  "cd /opt/theval && pip install -e . --no-deps",
                  "cd /opt/theval && python tools/download_external_models.py --all")
    .env({"PYTHONUNBUFFERED": "1"})
)
theval_image = theval_image.add_local_dir(ROOT / "bench", f"{REMOTE}/bench", ignore=["**/__pycache__", "*-settings.json"])

app = modal.App("kao-theval")
work_vol = modal.Volume.from_name("kao-work", create_if_missing=False)


def _with_commits(cmd, env, every_s=240):
    p = subprocess.Popen(["bash", "-c", cmd], cwd=REMOTE, env=env)
    stop = threading.Event()

    def loop():
        while not stop.wait(every_s):
            try:
                work_vol.commit()
            except Exception as e:
                print("commit failed:", e, flush=True)

    threading.Thread(target=loop, daemon=True).start()
    rc = p.wait()
    stop.set()
    work_vol.commit()
    return rc


def _pack(globs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for g in globs:
            for p in Path(REMOTE).glob(g):
                if p.is_file() and p.stat().st_size < 3_000_000:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
    return buf.getvalue()


@app.function(image=theval_image, gpu="L4", volumes={"/work": work_vol}, timeout=90 * 60, cpu=8, memory=32 * 1024)
def theval_remote(which: str, git: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE="Modal L4", KAO_GIT=git)
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    rc = _with_commits(f"python bench/f1_theval.py {which}", env)
    print("exit", rc, flush=True)
    return _pack([f"results/f1_theval_{which}.json"])


def _git():
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return (git.stdout.strip() or "none") + "-dirty"


@app.local_entrypoint()
def main(sets: str = "real,a,b,c,d"):
    calls = [theval_remote.spawn(w, _git()) for w in sets.split(",")]
    for c in calls:
        with tarfile.open(fileobj=io.BytesIO(c.get())) as t:
            t.extractall(ROOT, filter="data")
            print("pulled:", t.getnames())
