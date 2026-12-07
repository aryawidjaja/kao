"""Run the transport probe end to end: start bench/net_probe_modal.py (one Modal CPU container, no GPU), open the probe
page in headless Chrome on this Mac for each condition in turn, collect what the page measured, stop the Modal app,
and write one JSON with per-condition voice lateness, video delivery and WebRTC stats.

    .venv/bin/python scripts/net_probe_run.py --secs 60 --rounds 2 --out results/net_probe_<date>.json

Voice lateness of packet i = (arrival on the Mac - send time on the server) minus the smallest such value over the
whole run (all conditions share the two clocks, so the zero is common and the base delay of each path is comparable;
clock drift over ~10 min is ignored).
"""
import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from browser_smoke import CHROME, PORT  # noqa: E402

ALL = [("A_ws1_1880k", "ws1", 1880), ("B_ws1_400k", "ws1", 400), ("C_ws2_400k", "ws2", 400), ("D_webrtc", "rtc", 0),
       ("E_livekit", "lk", 0)]
CONDITIONS = ALL


async def cdp(method, params=None, expr=None):
    async with aiohttp.ClientSession() as s:
        tabs = await (await s.get(f"http://127.0.0.1:{PORT}/json")).json()
        page = next(t for t in tabs if t["type"] == "page")
        async with s.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=1 << 26) as ws:
            if expr is not None:
                method, params = "Runtime.evaluate", {"expression": expr, "returnByValue": True}
            await ws.send_json({"id": 1, "method": method, "params": params or {}})
            async for m in ws:
                d = json.loads(m.data)
                if d.get("id") == 1:
                    return d.get("result", {}).get("result", {}).get("value")


def pct(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return {"n": int(len(x)), "p50": round(float(np.percentile(x, 50)), 1), "p95": round(float(np.percentile(x, 95)), 1),
            "p99": round(float(np.percentile(x, 99)), 1), "max": round(float(x.max()), 1)}


def summarize(runs, zero):
    out = []
    for r in runs:
        v = np.asarray(r["voice"], float) - zero
        s = {"condition": r["name"], "round": r["round"], "mode": r["mode"], "video_kbps_target": r["kbps"], "error": r["error"],
             "voice_packets": int(len(v)), "voice_expected": int(r["secs"] / 0.08),
             "voice_lateness_ms": pct(v), "voice_over_200ms": int((v > 200).sum()), "voice_over_500ms": int((v > 500).sum()),
             "voice_over_1000ms": int((v > 1000).sum()), "ping_rtt_ms": pct(r["rtt"])}
        if r["voice_seq"]:
            seq = np.asarray(r["voice_seq"])
            s["voice_lost"] = int(seq.max() - seq.min() + 1 - len(np.unique(seq)))
        if r["chunks"]:
            c = np.asarray(r["chunks"], float)
            s["video_chunk_lateness_ms"] = pct(c[:, 1] - zero)
            s["video_chunks_received"] = int(len(c))
            s["video_kbit_s_received"] = round(float(c[:, 2].sum() * 8 * 8 / 1000 / r["secs"]), 1)
            s["video_server"] = r.get("server")
        if r["stats"]:
            def g(k):  # change of a cumulative counter between the first and last rows that report it
                rows = [x for x in r["stats"] if x.get(k) is not None]
                return (rows[-1][k] - rows[0][k]) if len(rows) > 1 else 0

            def span(k):
                rows = [x for x in r["stats"] if x.get(k) is not None]
                return ((rows[-1]["t"] - rows[0]["t"]) / 1000) if len(rows) > 1 else 1
            b = r["stats"][-1]
            dt = span("video_bytesReceived") or 1
            vrows = [x for x in r["stats"] if x.get("video_frameWidth")]
            b = {**b, **({"video_frameWidth": vrows[-1]["video_frameWidth"], "video_frameHeight": vrows[-1]["video_frameHeight"]} if vrows else {})}
            s["webrtc"] = {
                "path": next((x["path"] for x in reversed(r["stats"]) if x.get("path")), None),
                "audio_packets_lost": g("audio_packetsLost"), "audio_packets": g("audio_packetsReceived"),
                "audio_jitter_buffer_ms_mean": round(1000 * g("audio_jitterBufferDelay") / max(1, g("audio_jitterBufferEmittedCount")), 1),
                "audio_concealed_s": round(g("audio_concealedSamples") / 48000, 3), "audio_concealment_events": g("audio_concealmentEvents"),
                "video_kbit_s": round(8 * g("video_bytesReceived") / 1000 / dt, 1), "video_frames_decoded": g("video_framesDecoded"),
                "video_fps": round(g("video_framesDecoded") / (span("video_framesDecoded") or 1), 1), "video_frames_dropped": g("video_framesDropped"),
                "video_freezes": g("video_freezeCount"), "video_freeze_s": round(g("video_totalFreezesDuration"), 3),
                "video_packets_lost": g("video_packetsLost"), "video_nacks": g("video_nackCount"),
                "video_size": f"{b.get('video_frameWidth')}x{b.get('video_frameHeight')}",
                "video_jitter_buffer_ms_mean": round(1000 * g("video_jitterBufferDelay") / max(1, g("video_jitterBufferEmittedCount")), 1)}
        if r.get("lk_server"):
            s["livekit_server"] = r["lk_server"]
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--url", default="", help="use an already running probe server")
    ap.add_argument("--only", default="", help="comma list of condition names (default all)")
    a = ap.parse_args()
    global CONDITIONS
    if a.only:
        CONDITIONS = [c for c in ALL if c[0] in a.only.split(",")]
    log = Path(tempfile.mkstemp(prefix="kao-probe-", suffix=".log", dir=os.environ.get("TMPDIR"))[1])
    serve, app_id, url = None, None, a.url
    chrome = None
    try:
        if not url:
            serve = subprocess.Popen([str(ROOT / ".venv/bin/modal"), "serve", "bench/net_probe_modal.py"], cwd=ROOT,
                                     stdout=log.open("w"), stderr=subprocess.STDOUT)
            t0 = time.time()
            while time.time() - t0 < 600:
                time.sleep(3)
                txt = log.read_text()
                app_id = app_id or (re.findall(r"ap-[A-Za-z0-9]{10,}", txt) or [None])[0]
                m = re.findall(r"https://[a-z0-9.-]+\.modal\.run", txt)
                if m:
                    url = m[0]
                    break
                if serve.poll() is not None:
                    sys.exit("modal serve exited:\n" + txt[-2000:])
        info = None
        for _ in range(60):  # cold start
            try:
                info = asyncio.run(_get(url + "/info"))
                break
            except Exception:
                time.sleep(3)
        if info is None:
            sys.exit(f"probe server never answered at {url} (see {log})")
        try:
            info["nat"] = asyncio.run(_get(url + "/natinfo"))
        except Exception as e:  # noqa: BLE001
            info["nat"] = f"error {e}"
        print("server", url, info)
        prof = tempfile.mkdtemp(prefix="kao-chrome-", dir=os.environ.get("TMPDIR"))
        chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}",
                                   "--autoplay-policy=no-user-gesture-required", "--mute-audio", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):  # wait until Chrome's DevTools port answers (cold start can take > 3 s)
            time.sleep(1)
            try:
                asyncio.run(cdp(None, expr="1"))
                break
            except Exception:
                pass
        runs = []
        for rnd in range(a.rounds):
            for name, mode, kbps in CONDITIONS:
                asyncio.run(cdp("Page.navigate", {"url": f"{url}/?mode={mode}&kbps={kbps}&secs={a.secs}"}))
                t1 = time.time()
                while time.time() - t1 < a.secs + 60:
                    time.sleep(2)
                    try:
                        if asyncio.run(cdp(None, expr="window.probe && window.probe.done()")):
                            break
                    except Exception:
                        pass
                raw = asyncio.run(cdp(None, expr="window.probe && window.probe.result()"))
                r = json.loads(raw) if raw else {"mode": mode, "kbps": kbps, "secs": a.secs, "voice": [], "voice_seq": [],
                                                 "chunks": [], "rtt": [], "stats": [], "error": "page gave no result"}
                r.update(name=name, round=rnd)
                runs.append(r)
                print(f"{name} round {rnd}: {len(r['voice'])} voice packets, error={r['error']}")
    finally:
        if chrome:
            chrome.terminate()
            chrome.wait(timeout=10)
        if serve:
            serve.terminate()
            try:
                serve.wait(timeout=20)
            except subprocess.TimeoutExpired:
                serve.kill()
            app_id = app_id or (re.findall(r"ap-[A-Za-z0-9]{10,}", log.read_text()) or [None])[0]
            if app_id:
                subprocess.run([str(ROOT / ".venv/bin/modal"), "app", "stop", "-y", app_id], capture_output=True)
                print("stopped", app_id)
    allv = [x for r in runs for x in r["voice"]]
    zero = float(min(allv)) if allv else 0.0
    git = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    res = {"summary": summarize(runs, zero),
           "setup": {"voice": "320 B every 80 ms (Opus 32 kbit/s per Moshi frame)", "video_ws": "8 frames back to back per 0.5 s chunk, "
                     "app flow control (drop while 2 unacked or oldest > 1 s)", "video_webrtc": "aiortc VP8, real AURA frames 384 px 16 fps, "
                     "rate set by WebRTC congestion control", "voice_webrtc": "unordered, maxRetransmits 0 data channel; plus an Opus "
                     "audio track measured with getStats", "secs_per_condition": a.secs, "rounds": a.rounds,
                     "order": "A B C D, repeated (interleaved)", "lateness_zero_ms": zero},
           "server": info,
           "metadata": {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                        "client": "headless Google Chrome on the Mac in Jakarta (remote control, no model)",
                        "server_url": url, "kao_git": git, "command": " ".join(sys.argv)},
           "raw": [{k: r.get(k) for k in ("name", "round", "voice", "chunks", "rtt", "stats", "ice", "sdp_answer", "offer_candidates", "gather_ms", "lk_server", "lk_client", "connect_ms")} for r in runs]}
    if a.out:
        Path(ROOT / a.out).write_text(json.dumps(res))
        print("wrote", a.out)
    print(json.dumps(res["summary"], indent=1))
    return res


async def _get(u):
    async with aiohttp.ClientSession() as s:
        async with s.get(u, timeout=aiohttp.ClientTimeout(total=20)) as r:
            r.raise_for_status()
            return await r.json()


if __name__ == "__main__":
    res = main()
    s = res["summary"]
    assert len(s) == len(CONDITIONS) * max(1, len({x["round"] for x in s})), "every condition ran"
    assert all(x["voice_packets"] > 0.5 * x["voice_expected"] for x in s if not x["error"]), "voice packets arrived"
    print("ok")
