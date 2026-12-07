"""Serve the transport probe (bench/net_probe.py) on one Modal CPU container: no GPU, no model.

    modal serve bench/net_probe_modal.py     # scripts/net_probe_run.py starts it, drives Chrome, and stops it

Same Modal web proxy as the kao app (app/modal_app.py), so the websocket path is the one the app uses; WebRTC media
goes over UDP straight from the container (STUN only, as in modal-examples 07_web/webrtc/webrtc_yolo.py).
"""
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PORT = 8999
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("aiohttp==3.11.18", "numpy", "aiortc", extra_options="--only-binary=av")
         .pip_install("livekit==1.2.1", "pyjwt==2.10.1", "aiohttp==3.11.18")  # keep aiohttp 3.11.18 (see net_probe.lk_session)
         .env({"PYTHONUNBUFFERED": "1", "KAO_MACHINE": "Modal CPU (2 cores)", "KAO_ICE_DEBUG": "1"})
         .add_local_file(ROOT / "bench/net_probe.py", "/root/probe/net_probe.py")
         .add_local_file(ROOT / "bench/net_probe.html", "/root/probe/net_probe.html")
         .add_local_file(ROOT / "media/generated/live_duplex_l40sx3_s4_c05.mp4", "/root/probe/net_probe_face.mp4"))
app = modal.App("kao-net-probe", image=image)


CLOUD = os.environ.get("KAO_PROBE_CLOUD") or None  # e.g. gcp / aws / azure; None lets Modal choose


@app.function(cpu=2, memory=2048, timeout=30 * 60, scaledown_window=60, max_containers=1, cloud=CLOUD,
              secrets=[modal.Secret.from_name("kao-livekit")])
@modal.concurrent(max_inputs=8)
@modal.web_server(PORT, startup_timeout=120)
def serve():
    subprocess.Popen(["python", "/root/probe/net_probe.py", "--port", str(PORT)])
