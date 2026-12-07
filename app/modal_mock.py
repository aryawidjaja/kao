"""The mock server (app/mock_server.py: echo voice, synthetic face, no model) on one Modal CPU container, so the
LiveKit path (app/lk_bridge.py, page ?transport=lk) can be tested end to end with the kao-livekit secret without GPUs.

    modal serve app/modal_mock.py        # then open <url>/?transport=lk
"""
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("aiohttp==3.11.18", "numpy", "pillow", "pyjwt==2.10.1", "livekit==1.2.1")
         .pip_install("av==19.0.2", extra_options="--only-binary=av")
         .env({"PYTHONUNBUFFERED": "1"})
         .add_local_dir(ROOT / "app", "/root/kao/app", ignore=["**/__pycache__", "*-settings.json"]))
app = modal.App("kao-mock", image=image)


@app.function(cpu=2, memory=2048, timeout=30 * 60, scaledown_window=60, max_containers=1,
              secrets=[modal.Secret.from_name("kao-livekit")])
@modal.concurrent(max_inputs=8)
@modal.web_server(8770, startup_timeout=120)
def serve():
    subprocess.Popen(["python", "/root/kao/app/mock_server.py", "--host", "0.0.0.0", "--port", "8770"])
