"""Modal app "kao-f1": the F1 face benchmark (docs/research/benchmarks.md, section B) on public data.

kao-val-100 = the first 100 ids of kyutai/AURA-Dataset aura-1.3b validation (metadata.jsonl order) that have a video in
Hallo3's videos.tgz. Per id: reference = frame 0 of the Hallo3 clip as-is (720x1080), audio = the dataset's 10 s
synthetic speech WAV (unrelated to the clip, as the AURA paper pairs its Hallo3 test), prompt = AURA's default
"a person is talking" (as kao's app; the dataset recipe uses the Hallo3 caption for 145 of 200 ids: a documented
deviation). Real set for FID/FVD/JEDi = the same 100 Hallo3 clips.

Data stays on Modal (kao-work:/f1). Licences: AURA-Dataset CC BY-NC 4.0, Hallo3 CC BY-NC-ND 4.0: metrics only, no
frames or videos leave Modal, nothing is re-hosted.

    .venv/bin/modal run bench/modal_f1.py --prep                                  # CPU: refs, real clips, manifest
    .venv/bin/modal run bench/modal_f1.py --gen "a,b,c,d"                         # one L40S per config, in parallel
    .venv/bin/modal run bench/modal_f1.py --metrics "python bench/f1_metrics.py ..." # metrics image (L4)
"""

import io
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/kao"
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"
SAGE_TAG, SAGE_ARCH = "v2.2.0", "8.9"
DATASET_REV = "ab86d54e9fef200ac661483af275ef9514f7b4a0"  # kyutai/AURA-Dataset (same as train/modal_pilot.py)
HALLO3 = "https://huggingface.co/datasets/fudan-generative-ai/hallo3_training_data/resolve/main"
VAL = "/work/pilot1/aura_dataset_val/data/aura-1.3b/validation"  # downloaded by train/modal_pilot.py --prep

# --- identical to bench/modal_sage.py (cached layers are reused) ---
gen_image = (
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
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "KAO_AURA_COMMIT": AURA_COMMIT, "KAO_SAGE_TAG": SAGE_TAG,
          "KAO_SAGE_ARCH": SAGE_ARCH})
)
# --- end of the shared definition ---
for d in ("bench", "media"):
    gen_image = gen_image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", ignore=["**/__pycache__", "generated", "*-settings.json"])

prep_image = modal.Image.debian_slim(python_version="3.12").apt_install("curl", "ffmpeg")

# Metrics image: the kao-metrics SyncNet image (bench/modal_metrics.py, same layers) plus FID / FVD / JEDi / CSIM / WE.
SYNCNET_DIR = "/opt/syncnet_python"
SYNCNET_COMMIT = "907c0b579c2e2d83f0eae1b2ac9e720cde4e5623"
VGG = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data"
metrics_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "wget", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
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
    # --- end of the kao-metrics layers ---
    .apt_install("build-essential")
    .pip_install("clean-fid==0.1.35", "insightface==0.7.3", "onnxruntime-gpu==1.22.0", "scikit-learn",
                 "videojedi==1.1.0", "requests", "pyyaml")
)
for d in ("bench", "media"):
    metrics_image = metrics_image.add_local_dir(ROOT / d, f"{REMOTE}/{d}",
                                                ignore=["**/__pycache__", "generated", "*-settings.json"])

app = modal.App("kao-f1")
hf_cache = modal.Volume.from_name("kao-hf", create_if_missing=False)
work_vol = modal.Volume.from_name("kao-work", create_if_missing=False)

# Generation configs. All: AURA-1.3B, torch.compile, patches bf16_linear,vae_fuse_norm_silu,vae_channels_last (the
# served patches on any GPU without Sage), 10 s of audio. Only chunk size, steps and seed change.
CONFIGS = {
    "a": {"chunk_patch": "", "steps": 4, "seed": 42, "label": "1 s chunks, 4 steps (released schedule), seed 42"},
    "b": {"chunk_patch": "fpb2w2", "steps": 2, "seed": 42, "label": "0.5 s chunks, 2 steps (served app), seed 42"},
    "c": {"chunk_patch": "", "steps": 4, "seed": 1042, "label": "as a, seed 1042 (seed floor)"},
    "d": {"chunk_patch": "fpb2w2", "steps": 4, "seed": 42, "label": "0.5 s chunks, 4 steps, seed 42 (isolates chunk size)"},
}


@app.function(image=prep_image, volumes={"/work": work_vol}, timeout=60 * 60, cpu=8, memory=8 * 1024)
def prep_remote(n: int = 100) -> str:
    import json
    import os

    meta = [json.loads(line) for line in open(f"{VAL}/metadata.jsonl")]
    assert len(meta) == 200, len(meta)
    os.makedirs("/tmp/h3", exist_ok=True)
    Path("/tmp/want.txt").write_text("".join(f"videos/{m['id']}.mp4\n" for m in meta))
    Path("/tmp/wantc.txt").write_text("".join(f"caption/{m['id']}.txt\n" for m in meta))
    t0 = time.time()
    # stream the 46 GB archive through tar; only the 200 validation clips are written
    subprocess.run(f"curl -sSfL {HALLO3}/videos.tgz | tar -xz -C /tmp/h3 -T /tmp/want.txt", shell=True)
    subprocess.run(f"curl -sSfL {HALLO3}/caption.tgz | tar -xz -C /tmp/h3 -T /tmp/wantc.txt", shell=True)
    log = [f"extract {time.time() - t0:.0f} s"]
    for d in ("ref", "real", "caption"):
        os.makedirs(f"/work/f1/{d}", exist_ok=True)
    rows = []
    for m in meta:
        src = f"/tmp/h3/videos/{m['id']}.mp4"
        if not os.path.exists(src):
            continue
        pr = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", src],
            capture_output=True, text=True).stdout)
        st = pr["streams"][0]
        subprocess.run(["cp", src, f"/work/f1/real/{m['id']}.mp4"], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vframes", "1", f"/work/f1/ref/{m['id']}.png"],
                       check=True)
        cap = f"/tmp/h3/caption/{m['id']}.txt"
        if os.path.exists(cap):
            subprocess.run(["cp", cap, f"/work/f1/caption/{m['id']}.txt"], check=True)
        rows.append({"id": m["id"], "prompt_source": m["prompt_source"], "audio": f"{VAL}/{m['audio']}",
                     "ref": f"/work/f1/ref/{m['id']}.png", "real": f"/work/f1/real/{m['id']}.mp4",
                     "real_width": st["width"], "real_height": st["height"], "real_fps": st["r_frame_rate"],
                     "real_frames": st.get("nb_frames"), "real_duration_s": float(pr["format"]["duration"])})
        if len(rows) == n:
            break
    man = {"ids": rows, "n": len(rows), "found_of_200": sum(os.path.exists(f"/tmp/h3/videos/{m['id']}.mp4") for m in meta),
           "dataset_rev": DATASET_REV, "hallo3": HALLO3, "selection": f"first {n} metadata.jsonl rows with a Hallo3 video"}
    Path("/work/f1/manifest.json").write_text(json.dumps(man, indent=1))
    work_vol.commit()
    du = subprocess.run(["du", "-sh", "/work/f1"], capture_output=True, text=True).stdout
    durs = sorted(r["real_duration_s"] for r in rows)
    return "\n".join(log + [f"found {man['found_of_200']} of 200, kept {len(rows)}", du,
                            f"real durations min {durs[0]:.1f} median {durs[len(durs) // 2]:.1f} max {durs[-1]:.1f} s",
                            f"sizes {sorted({(r['real_width'], r['real_height'], r['real_fps']) for r in rows})}"])


def _with_commits(cmd: str, env: dict, every_s: int = 240) -> int:
    """Run cmd; commit the work Volume every few minutes so a timeout keeps finished clips (the script resumes)."""
    p = subprocess.Popen(["bash", "-c", cmd], cwd=REMOTE, env=env)
    stop = threading.Event()

    def loop():
        while not stop.wait(every_s):
            try:
                work_vol.commit()
            except Exception as e:  # a commit failing must not kill the run
                print("commit failed:", e, flush=True)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    rc = p.wait()
    stop.set()
    work_vol.commit()
    return rc


def _pack(globs) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for g in globs:
            for p in Path(REMOTE).glob(g):
                if p.is_file() and p.stat().st_size < 3_000_000 and p.suffix in {".json", ".png", ".txt", ".csv"}:
                    t.add(p, arcname=str(p.relative_to(REMOTE)))
    return buf.getvalue()


@app.function(image=gen_image, gpu="L40S", volumes={"/cache": hf_cache, "/work": work_vol}, timeout=75 * 60, cpu=8,
              memory=32 * 1024)
def gen_remote(cfg: str, git: str, n: int) -> bytes:
    import os

    c = CONFIGS[cfg]
    env = dict(os.environ, KAO_MACHINE=f"Modal L40S (cuda 12.8 devel + sageattention {SAGE_TAG}, not used)",
               KAO_GIT=git, HF_HUB_OFFLINE="1")
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    cmd = (f"python bench/f1_generate.py --config {cfg} --chunk-patch '{c['chunk_patch']}' --steps {c['steps']} "
           f"--seed {c['seed']} --n {n} --out /work/f1/gen/{cfg}")
    rc = _with_commits(cmd, env)
    print("exit", rc, flush=True)
    return _pack(["results/f1_gen_*.json"])  # the json carries a "complete" flag


@app.function(image=metrics_image, gpu="L4", volumes={"/work": work_vol}, timeout=60 * 60, cpu=4, memory=16 * 1024)
def metrics_remote(cmd: str, git: str) -> bytes:
    import os

    env = dict(os.environ, KAO_MACHINE="Modal L4", KAO_GIT=git)
    os.makedirs(f"{REMOTE}/results", exist_ok=True)
    rc = _with_commits(cmd, env)
    print("exit", rc, flush=True)
    return _pack(["results/f1_*.json", "results/syncnet_f1_*.json"])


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
def main(prep: bool = False, gen: str = "", n: int = 100, metrics: str = "", syncnet: str = "", shard: int = 25):
    """--metrics: ';'-separated commands, one L4 each, in parallel. --syncnet "real,a,b": SyncNet in shards."""
    if metrics:
        calls = [metrics_remote.spawn(c, _git()) for c in metrics.split(";")]
        for c in calls:
            _extract(c.get())
        return
    if syncnet:
        import json as _json
        tmp = ROOT / ".cache/f1_manifest.json"  # ids only (no media); `volume get ... -` adds trailing text
        subprocess.run([str(ROOT / ".venv/bin/modal"), "volume", "get", "--force", "kao-work", "/f1/manifest.json",
                        str(tmp)], check=True, capture_output=True)
        ids = _json.load(open(tmp))["ids"][:n]
        cmds = []
        for s in syncnet.split(","):
            paths = [r["real"] if s == "real" else f"/work/f1/gen/{s}/{r['id']}.mp4" for r in ids]
            for k in range(0, len(paths), shard):
                cmds.append(f"python bench/syncnet_eval.py --tag f1_{s}_{k // shard:02d} --no_reference --clips "
                            + " ".join(paths[k:k + shard]))
        calls = [metrics_remote.spawn(c, _git()) for c in cmds]
        for c in calls:
            _extract(c.get())
        return
    if prep:
        print(prep_remote.remote(n))
        return
    if gen:
        cfgs = gen.split(",")
        assert all(c in CONFIGS for c in cfgs), cfgs
        calls = [gen_remote.spawn(c, _git(), n) for c in cfgs]
        for c in calls:
            _extract(c.get())
