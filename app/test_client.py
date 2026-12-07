"""Headless end-to-end check of a running kao server (app/server.py) or the mock (app/mock_server.py).

Streams a test clip as the caller in real time (80 ms frames), collects Moshi's audio, text and per-frame timings and
the face frames, and checks them. Face frames are scored as the page would present them: the agent audio starts
playing D seconds after its first sample arrived, so frame k is due at t_audio0 + D + k / fps; a frame that arrives
after that is late. Reported for a fixed D (--delay, default 3.0 s, the page's starting value), for the page's adaptive
growth rule replayed on the same arrivals, and as the smallest fixed D that would have had no late frame.

    .venv/bin/python app/test_client.py --server http://127.0.0.1:8770                    # the mock
    .venv/bin/python app/test_client.py --server https://<...>.modal.run --token TOKEN \
        --seconds 20 --out results/app_smoke_<date>.json                                 # the real server
"""
import argparse
import asyncio
import json
import struct
import subprocess
import sys
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME, SR, FPS = 1920, 24000, 16


def pct(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return None
    return {"n": int(len(xs)), "p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)),
            "p99": float(np.percentile(xs, 99)), "max": float(xs.max()), "min": float(xs.min())}


def adaptive_sim(rows, d0, margin=0.2, window=20.0, pct=0.95, urgent=0.15):
    """The page's growth rule (app/web/app.js adapt) replayed on (arrival_s, need_s) in arrival order: a frame is late
    if its need exceeds the delay applied when it arrives; a frame later than the delay by more than `urgent` grows it
    at once to max(pct-th percentile of the needs in the last `window` s, that need) + margin. Growth and shrinking in
    pauses are left out (no voice-activity data here), so this is the page's behaviour for stalls only."""
    d, late, hist, grows = d0, 0, [], 0
    for t, need in rows:
        hist.append((t, need))
        if need > d:
            late += 1
        if need > d + urgent:
            w = sorted(n for tt, n in hist if t - tt <= window)
            nd = max(d, w[min(len(w) - 1, int(pct * len(w)))] + margin, need + margin)
            grows += nd > d
            d = nd
    return {"start_s": d0, "margin_s": margin, "window_s": window, "pct": pct, "late_frames": late,
            "final_delay_s": round(d, 4), "grow_events": grows}


def jpeg_size(b):
    """(width, height) from a baseline/progressive JPEG's SOF marker, or None."""
    if b[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            return None
        m, seg = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + seg
    return None


async def run(server, token, seconds, clip, delay, tail, down_kbps=0.0, opus=False, video="jpeg", flow="adaptive",
              save_frames=""):
    with wave.open(str(clip)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 24 kHz mono int16"
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    n_frames = int(seconds / 0.08)
    pcm = np.concatenate([pcm, np.zeros(max(0, n_frames * FRAME - len(pcm)), np.int16)])
    url = server.replace("https://", "wss://").replace("http://", "ws://").rstrip("/") + f"/api/chat?token={token}"
    st = {"ack_at": {}, "dropped": [], "audio_samples": 0, "text": [], "timings": [], "rtts": [], "ready": None, "frames": [], "chunks": [],
          "t_audio0": None, "jpeg_sizes": set(), "bad_jpeg": 0, "audio_arrivals": [], "levels": [], "t_free": 0.0}
    t_conn = time.perf_counter()
    async with aiohttp.ClientSession() as s, s.ws_connect(url, max_msg_size=1 << 23,
                                                          timeout=aiohttp.ClientWSTimeout(ws_close=10)) as ws:
        # voice codec: with --opus the server sends Moshi's voice as 20 ms Opus packets (as to a browser); they are
        # counted, not decoded (480 samples each at 24 kHz). The caller's audio stays PCM (the server takes both).
        await ws.send_str(json.dumps({"type": "hello", "audio": "opus" if opus else "pcm", "video": video, "flow": flow}))
        # face video: with video="h264" every frame is decoded here with PyAV, and a fresh decoder is started at each
        # IDR, so the check also proves that every chunk decodes on its own (as the page relies on after a drop).
        hdec = [None]

        async def reader():
            async for m in ws:
                now = time.perf_counter()
                if m.type == aiohttp.WSMsgType.TEXT:
                    d = json.loads(m.data)
                    if d["type"] == "ready":
                        st["ready"] = d
                    elif d["type"] == "frame":
                        st["timings"].append(d)
                    elif d["type"] == "chunk":
                        st["chunks"].append({**d, "arrived_s": now})
                        st["ack_at"][d["first_frame"] + d["frames"] - 1] = d["r"]
                    elif d["type"] == "dropped":
                        st["dropped"].append(d)
                    elif d["type"] == "codec":
                        st["codec"] = d
                    elif d["type"] == "video_level":
                        st["levels"].append({**d, "at_s": now})
                    elif d["type"] == "busy":
                        raise RuntimeError("server busy")
                elif m.type == aiohttp.WSMsgType.BINARY:
                    if down_kbps:  # emulate a slow downlink: read no faster than down_kbps; TCP backs up behind us
                        st["t_free"] = max(now, st["t_free"]) + len(m.data) * 8 / (down_kbps * 1000)
                        await asyncio.sleep(max(0.0, st["t_free"] - time.perf_counter()))
                        now = time.perf_counter()
                    k = m.data[0]
                    if k == 1:
                        if st["t_audio0"] is None:
                            st["t_audio0"] = now
                        st["audio_arrivals"].append((now, st["audio_samples"]))
                        st["audio_samples"] += (len(m.data) - 1) // 2
                    elif k == 7:
                        if st["t_audio0"] is None:
                            st["t_audio0"] = now
                        st["audio_arrivals"].append((now, st["audio_samples"]))
                        st["audio_samples"] += 480
                        st["audio_bytes"] = st.get("audio_bytes", 0) + len(m.data)
                    elif k == 2:
                        st["text"].append(m.data[1:].decode())
                    elif k == 3:
                        idx = struct.unpack("<I", m.data[1:5])[0]
                        size = jpeg_size(m.data[5:])
                        if size is None:
                            st["bad_jpeg"] += 1
                        else:
                            st["jpeg_sizes"].add(size)
                            if save_frames and idx % 16 == 0:
                                Path(f"{save_frames}/frame_{idx:05d}.jpg").write_bytes(bytes(m.data[5:]))
                        st["frames"].append((idx, now, len(m.data) - 5))
                        if idx in st["ack_at"]:  # end-to-end flow control, as the page does
                            await ws.send_str(json.dumps({"type": "ack", "r": st["ack_at"].pop(idx)}))
                    elif k == 8:
                        idx, key = struct.unpack("<I", m.data[1:5])[0], m.data[5] == 1
                        size = None
                        try:
                            import av
                            if key:
                                hdec[0] = av.CodecContext.create("h264", "r")
                            if hdec[0] is not None:
                                for fr in hdec[0].decode(av.Packet(bytes(m.data[6:]))):
                                    size = (fr.width, fr.height)
                                    if save_frames and idx % 16 == 0:  # one frame per second, to look at
                                        fr.to_image().save(f"{save_frames}/frame_{idx:05d}.png")
                        except Exception:  # noqa: BLE001
                            size = None
                        if size is None:
                            st["bad_jpeg"] += 1
                        else:
                            st["jpeg_sizes"].add(size)
                        st["frames"].append((idx, now, len(m.data) - 6))
                        if idx in st["ack_at"]:
                            await ws.send_str(json.dumps({"type": "ack", "r": st["ack_at"].pop(idx)}))
                    elif k == 5:
                        st["rtts"].append(1000 * (now - struct.unpack("d", m.data[1:9])[0]))

        task = asyncio.create_task(reader())
        while st["ready"] is None:
            if task.done():
                task.result()
            await asyncio.sleep(0.05)
        t_ready = time.perf_counter()
        t_next = time.perf_counter()
        t_send0 = t_next
        for i in range(n_frames):
            await ws.send_bytes(b"\x01" + pcm[i * FRAME:(i + 1) * FRAME].tobytes())
            if i % 12 == 0:
                await ws.send_bytes(b"\x05" + struct.pack("d", time.perf_counter()))
            t_next += 0.08
            await asyncio.sleep(max(0.0, t_next - time.perf_counter()))
        await asyncio.sleep(tail)  # let the last face chunks arrive
        await ws.close()
        task.cancel()

    ms = np.array([t["ms"] for t in st["timings"]])
    t_a0 = st["t_audio0"]
    frames = sorted(st["frames"])
    fps = float((st["ready"].get("face") or {}).get("fps") or st["ready"].get("fps") or FPS)
    need = [arr - t_a0 - idx / fps for idx, arr, _ in frames]  # D needed per frame
    late = int(sum(x > delay for x in need))
    by_arrival = sorted(st["frames"], key=lambda f: f[1])
    sim = adaptive_sim([(arr - t_a0, arr - t_a0 - idx / fps) for idx, arr, _ in by_arrival], delay)
    idxs = [f[0] for f in frames]
    steady = [c for c in st["chunks"] if c["r"] >= 3]
    res = {
        "server": server.split("?")[0], "server_ready": st["ready"],
        "connect_to_ready_s": round(t_ready - t_conn, 2), "seconds_streamed": round(n_frames * 0.08, 2),
        "caller_clip": str(clip.relative_to(ROOT)) if clip.is_relative_to(ROOT) else str(clip),
        "moshi": {"frames_sent": n_frames, "frames_timed": len(ms), "late_frames_over_80ms": int((ms > 80).sum()),
                  "frame_ms": pct(ms), "lm_ms": pct([t["lm"] for t in st["timings"]]),
                  "speech_frames": int(sum(t.get("speech", True) for t in st["timings"])),
                  "audio_seconds_received": round(st["audio_samples"] / SR, 2),
                  "first_audio_after_first_send_s": round(t_a0 - t_send0, 3) if t_a0 else None,
                  "text": "".join(st["text"]).strip()},
        "face": {"frames_received": len(frames), "chunks_received": len(st["chunks"]),
                 "chunks_dropped": len(st["dropped"]), "frames_dropped": sum(d["frames"] for d in st["dropped"]),
                 "dropped_detail": st["dropped"],  # server's reason per dropped chunk (inflight, backlog_kb, total)
                 "frame_index_contiguous_from_0": idxs == list(range(len(idxs))),
                 "jpeg_sizes": sorted(st["jpeg_sizes"]), "bad_jpeg": st["bad_jpeg"],
                 "jpeg_kb_mean": round(float(np.mean([f[2] for f in frames])) / 1024, 1) if frames else None,
                 "fps": fps, "chunk": (st["ready"].get("face") or {}).get("chunk"),
                 "chunk_s": (st["ready"].get("face") or {}).get("chunk_s"),
                 "playback_delay_s": delay, "late_frames_at_fixed_delay": late, "adaptive_delay_sim": sim,
                 "delay_needed_s_client": pct(need), "delay_needed_max_s_client": round(max(need), 4) if need else None,
                 "server_D_s_all": pct([c["D_s"] for c in st["chunks"]]),
                 "server_D_s_steady": pct([c["D_s"] for c in steady]),
                 "server_tokens_to_frames_s_steady": pct([c["tokens_to_frames_s"] for c in steady]),
                 "server_denoise_ms_steady": pct([c["denoise_ms"] for c in steady]),
                 "server_decode_ms_steady": pct([c.get("decode_ms", 0.0) for c in steady]),
                 "server_jpeg_ms_steady": pct([c["jpeg_ms"] for c in steady]),
                 "server_jpeg_kb_per_chunk": pct([c.get("jpeg_kb", 0.0) for c in st["chunks"]]),
                 "chunks": [{k: v for k, v in c.items() if k != "arrived_s"} | {"arrived_after_audio0_s":
                            round(c["arrived_s"] - t_a0, 4)} for c in st["chunks"]]},
        "rtt_ms": pct(st["rtts"]),
        "down_kbps_emulated": down_kbps or None,
        # voice lateness: arrival of agent audio frame i minus (arrival of frame 0 + i * 80 ms); a growing value means
        # the voice queues behind video (the failure of 2026-11-29)
        "voice_lag_s": pct([a - st["audio_arrivals"][0][0] - n / SR for a, n in st["audio_arrivals"]])
        if st["audio_arrivals"] else None,
        "voice_codec": "opus" if opus else "pcm",
        "video_codec": (st.get("codec") or {}).get("video", "jpeg"),
        "flow": (st.get("codec") or {}).get("flow"),
        "video_kbit_s": round(sum(b for _, _, b in st["frames"]) * 8 / 1000 / max(1e-9, (st["frames"][-1][1] - st["frames"][0][1])), 1)
        if len(st["frames"]) > 1 else None,
        "voice_kbytes_per_s": round(st.get("audio_bytes", 0) / 1024 / max(1e-9, st["audio_samples"] / SR), 2) if opus else 48.0,
        "video_levels": [{k: v for k, v in x.items() if k != "at_s"} | {"after_audio0_s": round(x["at_s"] - t_a0, 3)}
                         for x in st["levels"]],
    }
    res["notes"] = ("Client clock: time.perf_counter on the caller machine. Frame k is due at t_audio0 + D + k/fps s, "
                    "t_audio0 = arrival of the first agent PCM message (as the page plays it). Server D_s = chunk r "
                    "frames-ready time minus (start of Moshi frame 0 + r * 1.0 s), the bench/live_duplex.py definition.")
    return res


def client_metadata(args):
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "app", "bench"],
                           capture_output=True, text=True).stdout.strip()
    return {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
            "command": " ".join(["python"] + sys.argv).replace(args.token, "<token>") if args.token else
            " ".join(["python"] + sys.argv),
            "client_machine": "caller: the Mac (remote control, no model), aiohttp " + aiohttp.__version__,
            "kao_git": (git.stdout.strip() or "none") + ("-dirty" if dirty else ""), "python": sys.version.split()[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--clip", default="media/clip4.wav")
    ap.add_argument("--delay", type=float, default=3.0, help="starting playback delay D (the page starts at 3.0 s)")
    ap.add_argument("--tail", type=float, default=4.0, help="seconds to keep listening after the clip")
    ap.add_argument("--out", default="")
    ap.add_argument("--down-kbps", type=float, default=0.0, help="emulate a slow downlink (0 = off)")
    ap.add_argument("--opus", action="store_true", help="ask for Moshi's voice as Opus, as the browser does")
    ap.add_argument("--video", choices=["jpeg", "h264"], default="jpeg", help="face codec to ask for (h264: decoded with PyAV)")
    ap.add_argument("--flow", choices=["adaptive", "fixed"], default="adaptive", help="fixed = the old 2-chunk / 1 s rule")
    ap.add_argument("--save-frames", default="", help="directory: save one decoded face frame per second (to look at)")
    a = ap.parse_args()
    r = asyncio.run(run(a.server, a.token, a.seconds, (ROOT / a.clip).resolve(), a.delay, a.tail, a.down_kbps, a.opus, a.video, a.flow,
                        a.save_frames))
    r["metadata"] = client_metadata(a)
    m, f = r["moshi"], r["face"]
    print(json.dumps({"moshi": {k: v for k, v in m.items() if k != "text"}, "text": m["text"][:200],
                      "face": {k: v for k, v in f.items() if k != "chunks"}, "rtt_ms": r["rtt_ms"],
                      "voice_lag_s": r["voice_lag_s"], "voice_codec": r["voice_codec"], "video_codec": r["video_codec"], "video_kbit_s": r["video_kbit_s"],
                      "voice_kbytes_per_s": r["voice_kbytes_per_s"], "video_levels": r["video_levels"]}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
        print("wrote", a.out)
    assert m["frames_timed"] >= m["frames_sent"] - 2, "server did not process every frame"
    assert m["audio_seconds_received"] > 0.8 * a.seconds, "too little audio came back"
    assert m["late_frames_over_80ms"] == 0, "Moshi missed its 80 ms deadline"
    assert f["bad_jpeg"] == 0 and all(w == h and w in (384, 320, 256, 192) for w, h in f["jpeg_sizes"]), \
        f"face frames must decode as square images at a VIDEO_LEVELS size: {f['jpeg_sizes']}"
    assert r["video_codec"] == a.video, f"asked for {a.video}, server sent {r['video_codec']}"
    assert r["voice_lag_s"]["max"] < 1.0, "the voice queued behind video"
    if not a.down_kbps:
        assert f["frames_received"] >= (a.seconds - 3) * f["fps"], "too few face frames came back"
    if not f["frames_dropped"]:
        assert f["frame_index_contiguous_from_0"], "face frame indices must run 0, 1, 2, ..."
    assert r["face"]["adaptive_delay_sim"]["late_frames"] <= r["face"]["late_frames_at_fixed_delay"]
    assert all(c["ready_s"] > c["tok_done_s"] for c in f["chunks"]), \
        "frames cannot be ready before their tokens"
    print("ok")
