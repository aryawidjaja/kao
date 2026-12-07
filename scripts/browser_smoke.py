"""End-to-end call in a real browser: headless Chrome opens the kao page with a WAV file as its microphone,
autostarts a call, and after --seconds reads the page's own call summary (window.kao.summary(): Opus or PCM,
Moshi frames, face frames late, delay, RTT, underruns) over the Chrome DevTools protocol. Nothing runs a model here:
the page talks to the server given by --server (the Modal app started by ./start.sh or scripts/app_smoke.sh).

    .venv/bin/python scripts/browser_smoke.py --server https://...modal.run --token T --seconds 30 --out results/x.json
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 9333


async def evaluate(expr):
    async with aiohttp.ClientSession() as s:
        tabs = await (await s.get(f"http://127.0.0.1:{PORT}/json")).json()
        page = next(t for t in tabs if t["type"] == "page")
        async with s.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=1 << 24) as ws:
            await ws.send_json({"id": 1, "method": "Runtime.evaluate", "params": {"expression": expr, "returnByValue": True}})
            async for m in ws:
                d = json.loads(m.data)
                if d.get("id") == 1:
                    return d["result"]["result"].get("value")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--clip", default="media/clip4.wav", help="played as the microphone (Chrome loops it)")
    ap.add_argument("--out", default="")
    ap.add_argument("--video", choices=["auto", "jpeg"], default="auto", help="jpeg forces the page's JPEG face path")
    ap.add_argument("--transport", choices=["ws", "lk"], default="ws", help="lk = LiveKit (app/lk_bridge.py)")
    ap.add_argument("--extra", default="", help="extra page query, e.g. gate=1&dtx=0 (LiveKit test knobs)")
    a = ap.parse_args()
    url = f"{a.server.rstrip('/')}/?token={a.token}&autostart=1" + ("&video=jpeg" if a.video == "jpeg" else "") + \
        ("&transport=lk" if a.transport == "lk" else "") + (f"&{a.extra}" if a.extra else "")
    prof = tempfile.mkdtemp(prefix="kao-chrome-", dir=os.environ.get("TMPDIR"))
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}",
                               "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                               f"--use-file-for-fake-audio-capture={(ROOT / a.clip).resolve()}",
                               "--autoplay-policy=no-user-gesture-required", "--mute-audio", "--window-size=1280,720", url],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0, live_at, opus = time.time(), None, None
        while time.time() - t0 < 600:  # the GPUs may still be waking
            time.sleep(2)
            try:
                s = asyncio.run(evaluate("window.kao && window.kao.summary()"))
            except Exception:
                continue
            if s and s.get("state") == "live" and live_at is None:
                live_at = time.time()
                print(f"live after {live_at - t0:.0f} s")
            if s and s.get("state") in ("error", "ended") and live_at is None:
                sys.exit(f"call did not start: {s.get('state')}")
            if live_at and time.time() - live_at >= a.seconds:
                break
        res = asyncio.run(evaluate("JSON.stringify(window.kao.summary())"))
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
    assert live_at, "call never went live"
    r = json.loads(res)
    r["metadata"] = {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                     "client": "headless Google Chrome on the Mac (remote control, no model), fake mic = " + a.clip,
                     "seconds_live": round(time.time() - live_at, 1), "server": a.server.split("?")[0],
                     "video_requested": a.video, "transport": a.transport, "extra": a.extra}
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
        print("wrote", a.out)
    return r


if __name__ == "__main__":
    r = main()
    if r.get("transport") == "lk":  # LiveKit: no page codecs; the server's scheduler and the browser's stats instead
        lkr = r.get("livekit") or {}
        assert lkr.get("server") and lkr["server"]["voice_sent"] > 0, "no voice published"
        assert lkr.get("video_frames_decoded", 0) > 0, "no face frames decoded"
        print("ok")
        raise SystemExit(0)
    assert r["audio_codec"] == "opus", "Chrome supports WebCodecs Opus: the call should use it"
    assert r["moshi_frames"] >= (r["metadata"]["seconds_live"] - 3) / 0.08, "the server must keep pace with the mic"
    assert r["moshi_late_frames"] == 0, "Moshi missed its 80 ms deadline"
    assert r["face_frames"] > 0, "no face frames arrived"
    print("ok")
