"""No-GPU stand-in for app/server.py, for developing and testing the web page on the Mac.

Same websocket protocol and message shapes. Instead of Moshi it echoes the caller's audio back (one 80 ms frame per
80 ms frame received) and reports made-up frame timings (~35 ms). Instead of AURA it sends synthetic 576x576 JPEG
frames (a moving gradient with the frame number and media time written on it) in chunks shaped like the real engine:
--chunk fpb2w2 (default) = 0.5 s chunks of 8 frames (5 for chunk 0), --chunk base = 1 s chunks of 16 (13 first).
Chunk r is sent once its tokens exist (bench/token_features.py frames_needed) and about 2.3 s after its audio started
(D_s ~ 2.3 s, close to the 3x L40S 1 s-chunk live run); the chunk covering t = 8 s is held back 1.2 s (a network
stall) so the page's adaptive delay has something to react to. A {"type": "jpeg_quality"} message changes the JPEG quality, as on the real server.
The page's {"type": "hello"} is answered like app/server.py: voice stays PCM (the mock echoes PCM), and the face is H.264
(app/face_codec.py, 384 px, 400 kbit/s, one IDR + P frames per chunk) when the page asks for it, else JPEG.
Nothing here is a measurement.

Usage:  nice -n 10 .venv/bin/python app/mock_server.py [--port 8770]    then open http://127.0.0.1:8770/
"""
import argparse
import asyncio
import io
import json
import math
import random
import struct
import time
from pathlib import Path

import sys

import numpy as np
from aiohttp import web
from PIL import Image, ImageDraw

WEB = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))
SR, FRAME, FPS, SIZE = 24000, 1920, 16, 576
CHUNK = {"fpb2w2": 8, "base": 16}  # video frames per chunk = vae_stride[0] (4) * frames_per_block
FPC = CHUNK["fpb2w2"]
FACE_LAG_S, START_DELAY_S = 2.3, 3.0  # --lag, --start


def tokens_needed(r, fpc):
    """Same rule as bench/token_features.py TokenFeatures.frames_needed (25 Hz features from 12.5 Hz tokens)."""
    return math.ceil(round((fpc * r + fpc - 1) * 25.0 / FPS) / 2) + 1


def face_rgb(k, size=SIZE):
    """Frame k as [size, size, 3] uint8 RGB (the JPEG frame below, without compression)."""
    img = Image.open(io.BytesIO(face_jpeg(k, 95)))
    return np.asarray(img.resize((size, size), Image.BILINEAR) if size != SIZE else img)


def face_jpeg(k, quality=75):
    """Frame k: diagonal gradient that drifts with time, a moving disc, and the frame number."""
    t = k / FPS
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    r = 0.5 + 0.5 * np.sin(2 * np.pi * (x + y + 0.25 * t))
    g = 0.5 + 0.5 * np.sin(2 * np.pi * (x - y + 0.15 * t) + 2.0)
    b = 0.5 + 0.5 * np.sin(2 * np.pi * (0.5 * x + 0.1 * t) + 4.0)
    img = Image.fromarray((np.stack([r, g, b], -1) * 200 + 30).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cx = SIZE / 2 + SIZE * 0.3 * np.cos(2 * np.pi * t / 4)
    d.ellipse([cx - 30, SIZE / 2 - 30, cx + 30, SIZE / 2 + 30], fill=(255, 255, 255))
    d.rectangle([16, 16, 250, 76], fill=(0, 0, 0))
    d.text((28, 26), f"mock frame {k}", fill=(255, 255, 255), font_size=22)
    d.text((28, 50), f"media t = {t:.3f} s", fill=(200, 200, 200), font_size=18)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


READY = {"type": "ready", "moshi": {"gpu": "mock (no GPU)", "device": "none", "config": "mock: echoes your audio",
                                    "frame_ms": 80, "sample_rate": SR, "seed": None},
         "face": {"gpu": "mock (no GPU)", "device": "none", "vae_device": "none", "jpeg_device": "cpu (PIL)", "steps": [], "fps": FPS, "chunk": "fpb2w2",
                  "frames_per_chunk": FPC, "chunk_s": FPC / FPS, "resolution": {"width": SIZE, "height": SIZE},
                  "patches": {}, "metadata": {"machine": "local mock"}},
         "fps": FPS, "start_delay_s": START_DELAY_S, "machine": "local mock", "kao_git": "n/a", "versions": {}, "mock": True}


async def chat(request):
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 22)
    await ws.prepare(request)
    await ws.send_str(json.dumps(READY))
    buf, n, t0, frames_sent, chunk = np.zeros(0, np.int16), 0, None, 0, 0
    pending, quality, video = [], [75], ["jpeg"]
    try:
        from face_codec import ChunkEncoder
        h264 = ChunkEncoder(fps=FPS)
    except Exception:  # no PyAV/libx264 here: JPEG only
        h264 = None

    cs = FPC / FPS

    async def send_chunk(r, at, first):
        tok_s = tokens_needed(r, FPC) * 0.08
        await asyncio.sleep(max(0.0, at - time.time()))
        count = FPC - 3 if r == 0 else FPC
        q = quality[0]
        if video[0] == "h264":
            frames = await asyncio.to_thread(lambda: h264.encode(np.stack([face_rgb(first + i, 384) for i in range(count)]), 400))
        else:
            frames = await asyncio.to_thread(lambda: [(face_jpeg(first + i, q), True) for i in range(count)])
        jpgs = [f for f, _ in frames]
        ready = time.time()
        if ws.closed:
            return
        await ws.send_str(json.dumps({"type": "chunk", "r": r, "first_frame": first, "frames": count,
                                      "tok_done_s": round(tok_s, 4), "ready_s": round(ready - t0, 4), "chunk_s": cs,
                                      "D_s": round(ready - (t0 + r * cs), 4), "tokens_to_frames_s": round(ready - t0 - tok_s, 4),
                                      "denoise_ms": 0.0, "decode_ms": 0.0, "jpeg_ms": 0.0,
                                      "jpeg_kb": round(sum(map(len, jpgs)) / 1024, 1), "jpeg_quality": q,
                                      "tokens_pushed": 1, "width": SIZE, "height": SIZE, "codec": video[0]}))
        for i, (j, key) in enumerate(frames):
            k = struct.pack("<I", first + i)
            await ws.send_bytes((b"\x08" + k + (b"\x01" if key else b"\x00") + j) if video[0] == "h264" else (b"\x03" + k + j))

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                m = json.loads(msg.data)
                if m.get("type") == "jpeg_quality":
                    quality[0] = int(min(95, max(30, m["value"])))
                elif m.get("type") == "hello":  # voice stays PCM (the mock echoes it); face H.264 if asked and possible
                    video[0] = "h264" if m.get("video") == "h264" and h264 is not None else "jpeg"
                    await ws.send_str(json.dumps({"type": "codec", "audio": "pcm", "video": video[0]}))
                continue
            if msg.type != web.WSMsgType.BINARY or not msg.data:
                continue
            kind, payload = msg.data[0], msg.data[1:]
            if kind == 0x05:
                await ws.send_bytes(b"\x05" + payload)
                continue
            if kind != 0x01:
                continue
            buf = np.concatenate([buf, np.frombuffer(payload, np.int16)])
            while buf.shape[0] >= FRAME:
                frame, buf = buf[:FRAME], buf[FRAME:]
                if t0 is None:
                    t0 = time.time()
                n += 1
                enc, lm, dec = random.gauss(2.5, 0.2), random.gauss(30.0, 0.6), random.gauss(2.3, 0.1)
                await ws.send_bytes(b"\x01" + frame.tobytes())
                await ws.send_str(json.dumps({"type": "frame", "n": n, "speech": n > 2, "ms": round(enc + lm + dec, 2),
                                              "encode": round(enc, 2), "lm": round(lm, 2), "decode": round(dec, 2)}))
                if n % 3 == 0:
                    await ws.send_bytes(b"\x02" + (" echo" if n % 6 else " mock").encode())
                while n >= tokens_needed(chunk, FPC):
                    slow = 1.2 if chunk == int(8 / cs) else 0.0
                    at = t0 + chunk * cs + FACE_LAG_S + random.uniform(-0.1, 0.1) + slow
                    pending.append(asyncio.create_task(send_chunk(chunk, at, frames_sent)))
                    frames_sent += FPC - 3 if chunk == 0 else FPC
                    chunk += 1
    finally:
        for p in pending:
            p.cancel()
    return ws


LK_BUSY = [False]


async def lk_session(request):
    """LiveKit mode (app/lk_bridge.py): start a mock call in a fresh room, return the browser's token. Voice = echo of
    the caller's microphone; face = synthetic frames ready ~0.9 s after their audio (a stand-in for AURA's lag)."""
    if LK_BUSY[0]:
        return web.json_response({"error": "busy"}, status=409)
    from lk_bridge import token
    room, hold = f"kao-mock-{int(time.time() * 1000)}", float(request.query.get("hold", "1.2"))
    LK_BUSY[0] = True
    # gate=1: the echo is silenced every other 2 s (Moshi's real voice has pauses); dtx=0: steady Opus packets
    asyncio.create_task(lk_mock_call(room, hold, request.query.get("gate") == "1", request.query.get("dtx", "1") != "0"))
    return web.json_response({"url": __import__("os").environ["LIVEKIT_URL"], "token": token("browser", room),
                              "room": room, "hold_s": hold})


async def lk_mock_call(room, hold, gate=False, dtx=True):
    from lk_bridge import LiveKitCall
    call = LiveKitCall(room, 384, FPS, hold, dtx=dtx)
    tasks = []
    try:
        if not await call.start():
            return
        tasks.append(asyncio.create_task(call.sched.run()))
        await call.event({**READY, "transport": "lk", "hold_s": hold})
        t0, n, chunk, first, timings, last_stats = None, 0, 0, 0, [], time.time()
        cs = FPC / FPS

        async def face_chunk(r, first, count, at):
            await asyncio.sleep(max(0.0, at - time.perf_counter()))
            for i in range(count):
                call.sched.face(first + i, await asyncio.to_thread(face_rgb, first + i, 384))

        while not call.caller_left.is_set():
            try:
                pcm = await asyncio.wait_for(call.mic.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if t0 is None:
                t0 = time.perf_counter()
                call.sched.set_t0(t0)
            if gate and (n // 25) % 2 == 1:  # 2 s of echo, 2 s of silence
                pcm = np.zeros_like(pcm)
            call.sched.voice(n, pcm)
            n += 1
            timings.append(round(random.gauss(35.0, 0.6), 2))
            if n % 6 == 0:
                await call.event({"type": "text", "text": " echo" if n % 12 else " mock"})
            while n >= tokens_needed(chunk, FPC):
                count = FPC - 3 if chunk == 0 else FPC
                # face lag like the real server's D (ready - chunk start, chunk wait included): ~0.9 s
                tasks.append(asyncio.create_task(face_chunk(chunk, first, count, t0 + chunk * cs + 0.9)))
                first += count
                chunk += 1
            if time.time() - last_stats > 1.0:
                last_stats = time.time()
                await call.event({"type": "frames", "ms": timings})
                timings = []
                await call.event({"type": "stats", **call.sched.summary()})
    finally:
        for t in tasks:
            t.cancel()
        await call.close()
        LK_BUSY[0] = False


def make_app():
    app = web.Application()
    app.router.add_get("/api/chat", chat)
    app.router.add_post("/api/lk_session", lk_session)
    app.router.add_get("/api/health", lambda r: web.json_response({"ok": True, "mock": True}))
    app.router.add_get("/", lambda r: web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"}))
    app.router.add_static("/", WEB)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--chunk", choices=sorted(CHUNK), default="fpb2w2")
    ap.add_argument("--lag", type=float, default=2.3, help="face ready this long after its audio (one H100, 2 steps: ~0.8)")
    ap.add_argument("--start", type=float, default=3.0, help="start_delay_s sent to the page (the GPU server sends 2.2)")
    a = ap.parse_args()
    FPC = CHUNK[a.chunk]
    FACE_LAG_S = a.lag
    READY["start_delay_s"] = a.start
    READY["face"].update(chunk=a.chunk, frames_per_chunk=FPC, chunk_s=FPC / FPS)
    assert tokens_needed(0, 16) == 13 and tokens_needed(0, 8) == 7  # as TokenFeatures.frames_needed
    j = face_jpeg(17)
    assert j[:2] == b"\xff\xd8" and j[-2:] == b"\xff\xd9" and Image.open(io.BytesIO(j)).size == (SIZE, SIZE)
    print(f"mock server (no model): http://127.0.0.1:{a.port}/   Ctrl-C to stop", flush=True)
    web.run_app(make_app(), host=a.host, port=a.port, print=None)
