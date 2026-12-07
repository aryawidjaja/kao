"""Transport probe: no model, CPU only. Sends kao-like traffic from a server (on Modal, near the GPUs) to a browser and
lets the page measure how late each voice packet arrives, so transports can be compared on the same path:

  /ws?role=all|voice|video&kbps=N   websocket: voice packets (320 B every 80 ms = Opus 32 kbit/s per Moshi frame) and/or
                                    face video (every 0.5 s one chunk of N kbit/s x 0.5 s, sent as 8 frames back to
                                    back, with the app's flow control: the page acks a chunk when its last frame arrives,
                                    a chunk is dropped while 2 are unacked or the oldest is unacked > 1 s)
  POST /offer                       WebRTC (aiortc): an Opus audio track, a VP8 video track of real AURA frames
                                    (384 px, 16 fps, looped), and an unordered no-retransmit data channel (id 0) carrying
                                    the same timestamped voice packets as the websocket

Every voice packet is [kind u8][seq u32][t_send f64 unix s][padding]; the page computes arrival - t_send, and the
analysis subtracts the minimum (one-way lateness; the clock offset cancels).

    python bench/net_probe.py --port 8999            # inside the container (bench/net_probe_modal.py)
"""
import argparse
import asyncio
import fractions
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from aiohttp import web

HERE = Path(__file__).resolve().parent
VOICE_DT, VOICE_BYTES, CHUNK_S, FRAMES = 0.08, 320, 0.5, 8
FPS, SIZE = 16, 384


def voice_packet(seq):
    return struct.pack("<BId", 1, seq, time.time()) + b"\0" * (VOICE_BYTES - 13)


async def ws_handler(req):
    ws = web.WebSocketResponse(max_msg_size=1 << 24, heartbeat=None)
    await ws.prepare(req)
    role, kbps = req.query.get("role", "all"), float(req.query.get("kbps", "0"))
    hi, lo, wake = [], [], asyncio.Event()  # the app's writer: voice/pings first, then video
    unacked, stats = {}, {"chunks_sent": 0, "chunks_dropped": 0}

    def out(m, video=False):
        (lo if video else hi).append(m)
        wake.set()

    async def writer():
        while not ws.closed:
            await wake.wait()
            wake.clear()
            while hi or lo:
                m = hi.pop(0) if hi else lo.pop(0)
                await ws.send_bytes(m)

    async def voice():
        seq, t0 = 0, time.perf_counter()
        while not ws.closed:
            out(voice_packet(seq))
            seq += 1
            await asyncio.sleep(max(0.0, t0 + seq * VOICE_DT - time.perf_counter()))

    async def video():
        n, t0 = 0, time.perf_counter()
        per = int(kbps * 1000 / 8 * CHUNK_S / FRAMES)
        while not ws.closed:
            now = time.time()
            old = min(unacked.values()) if unacked else now
            if len(unacked) >= 2 or now - old > 1.0 or lo:
                stats["chunks_dropped"] += 1
            else:
                unacked[n] = now
                stats["chunks_sent"] += 1
                for f in range(FRAMES):
                    out(struct.pack("<BIBd", 3, n, f, time.time()) + b"\0" * max(0, per - 14), video=True)
            n += 1
            await asyncio.sleep(max(0.0, t0 + n * CHUNK_S - time.perf_counter()))

    tasks = [asyncio.create_task(writer())]
    if role in ("all", "voice"):
        tasks.append(asyncio.create_task(voice()))
    if role in ("all", "video") and kbps > 0:
        tasks.append(asyncio.create_task(video()))
    try:
        async for m in ws:
            if m.type == web.WSMsgType.BINARY and m.data[:1] == b"\x05":  # ping: echo at once, ahead of video
                out(m.data)
            elif m.type == web.WSMsgType.TEXT:
                d = json.loads(m.data)
                if d.get("type") == "ack":
                    unacked.pop(int(d["chunk"]), None)
                elif d.get("type") == "stats":
                    await ws.send_str(json.dumps({"type": "stats", **stats}))
    finally:
        for t in tasks:
            t.cancel()
    return ws


def load_frames():
    import av
    src = HERE / "net_probe_face.mp4"
    out = []
    with av.open(str(src)) as c:
        for fr in c.decode(video=0):
            out.append(fr.reformat(width=SIZE, height=SIZE, format="yuv420p").to_ndarray())
    return out


FACE = None
PCS = set()


async def offer(req):
    from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
    from aiortc.mediastreams import MediaStreamTrack
    import av
    global FACE
    if FACE is None:
        FACE = load_frames()
    params = await req.json()

    class Face(MediaStreamTrack):
        kind = "video"

        def __init__(self):
            super().__init__()
            self.i, self.t0 = 0, None

        async def recv(self):
            if self.t0 is None:
                self.t0 = time.perf_counter()
            await asyncio.sleep(max(0.0, self.t0 + self.i / FPS - time.perf_counter()))
            fr = av.VideoFrame.from_ndarray(FACE[self.i % len(FACE)], format="yuv420p")
            fr.pts, fr.time_base = self.i * 90000 // FPS, fractions.Fraction(1, 90000)
            self.i += 1
            return fr

    class Tone(MediaStreamTrack):  # 20 ms frames of a quiet 220 Hz tone, so Opus sends real packets
        kind = "audio"

        def __init__(self):
            super().__init__()
            self.i, self.t0 = 0, None

        async def recv(self):
            if self.t0 is None:
                self.t0 = time.perf_counter()
            await asyncio.sleep(max(0.0, self.t0 + self.i * 0.02 - time.perf_counter()))
            t = (np.arange(960) + self.i * 960) / 48000
            pcm = (3000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16).reshape(1, -1)
            fr = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
            fr.sample_rate, fr.pts, fr.time_base = 48000, self.i * 960, fractions.Fraction(1, 48000)
            self.i += 1
            return fr

    pc = RTCPeerConnection(RTCConfiguration([RTCIceServer("stun:stun.l.google.com:19302")]))
    PCS.add(pc)
    dc = pc.createDataChannel("voice", negotiated=True, id=0, ordered=False, maxRetransmits=0)

    async def voice():
        seq, t0 = 0, time.perf_counter()
        while pc.connectionState not in ("closed", "failed"):
            if dc.readyState == "open":
                dc.send(voice_packet(seq))
                seq += 1
            await asyncio.sleep(max(0.0, t0 + (seq + 1) * VOICE_DT - time.perf_counter()) if dc.readyState == "open"
                                else 0.05)

    @pc.on("connectionstatechange")
    async def _():
        if pc.connectionState == "connected":
            asyncio.create_task(voice())
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            PCS.discard(pc)

    await pc.setRemoteDescription(RTCSessionDescription(sdp=params["sdp"], type=params["type"]))
    for t in pc.getTransceivers():
        if t.kind == "audio":
            pc.addTrack(Tone())
        elif t.kind == "video":
            pc.addTrack(Face())
    await pc.setLocalDescription(await pc.createAnswer())
    return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})


def stun_mapping():
    """Ask 3 STUN servers from one UDP socket which public address they see. Same port from all = endpoint-
    independent mapping (direct WebRTC can work); different ports = symmetric NAT (needs TURN against a strict peer)."""
    import os as _os
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", 0))
    s.settimeout(3)
    out = {}
    for h, port in (("stun.l.google.com", 19302), ("stun1.l.google.com", 19302), ("stun.cloudflare.com", 3478)):
        try:
            tid = _os.urandom(12)
            s.sendto(struct.pack("!HHI", 1, 0, 0x2112A442) + tid, (socket.gethostbyname(h), port))
            data, _ = s.recvfrom(2048)
            i = 20
            while i < len(data):
                t, ln = struct.unpack("!HH", data[i:i + 4])
                v = data[i + 4:i + 4 + ln]
                if t == 0x0020:
                    out[h] = "%s:%d" % (".".join(str(b ^ m) for b, m in zip(v[4:8], b"\x21\x12\xa4\x42")),
                                       struct.unpack("!H", v[2:4])[0] ^ 0x2112)
                i += 4 + ln + ((4 - ln % 4) % 4)
        except Exception as e:  # noqa: BLE001
            out[h] = f"error {e}"
    return {"local_port": s.getsockname()[1], "mapped": out}


async def natinfo(req):
    return web.json_response(await asyncio.get_running_loop().run_in_executor(None, stun_mapping))


async def lk_session(req):
    """LiveKit mode: start a bot in this container that joins a fresh room and publishes an Opus tone, the face video
    (VP8, 384 px, 16 fps, one layer) and the timestamped voice packets as unreliable data (topic "voice"); return a
    token for the browser to join the same room. Needs LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET."""
    import jwt  # PyJWT: a LiveKit access token is an HS256 JWT (docs.livekit.io tokens & grants); no livekit-api,
    from livekit import rtc  # which needs aiohttp >= 3.14.3 (that aiohttp broke websockets behind Modal's proxy)
    global FACE
    if FACE is None:
        FACE = load_frames()
    secs = float(req.query.get("secs", "60"))
    room_name = f"probe-{int(time.time() * 1000)}"

    def token(identity):
        t = int(time.time())
        claims = {"iss": os.environ["LIVEKIT_API_KEY"], "sub": identity, "nbf": t - 10, "exp": t + 3600,
                  "video": {"roomJoin": True, "room": room_name}}
        return jwt.encode(claims, os.environ["LIVEKIT_API_SECRET"], algorithm="HS256")

    async def bot():
        room = rtc.Room()
        await room.connect(os.environ["LIVEKIT_URL"], token("kao-bot"))
        asrc, vsrc = rtc.AudioSource(48000, 1), rtc.VideoSource(SIZE, SIZE)
        await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("voice", asrc),
                                                   rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        vopt = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA, simulcast=False, video_codec=rtc.VideoCodec.VP8,
                                       video_encoding=rtc.VideoEncoding(max_framerate=FPS, max_bitrate=600_000))
        await room.local_participant.publish_track(rtc.LocalVideoTrack.create_video_track("face", vsrc), vopt)
        while not any(p.identity == "browser" for p in room.remote_participants.values()):
            await asyncio.sleep(0.1)
        t0, end = time.perf_counter(), time.perf_counter() + secs + 15

        async def audio():
            fr = rtc.AudioFrame.create(48000, 1, 960)
            buf, i = np.frombuffer(fr.data, dtype=np.int16), 0
            while time.perf_counter() < end:
                t = (np.arange(960) + i * 960) / 48000
                np.copyto(buf, (3000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16))
                await asrc.capture_frame(fr)
                i += 1

        async def video():
            i = 0
            while time.perf_counter() < end:
                await asyncio.sleep(max(0.0, t0 + i / FPS - time.perf_counter()))
                vsrc.capture_frame(rtc.VideoFrame(SIZE, SIZE, rtc.VideoBufferType.I420, FACE[i % len(FACE)].tobytes()))
                i += 1

        async def voice():
            seq = 0
            while time.perf_counter() < end:
                await room.local_participant.publish_data(voice_packet(seq), reliable=False, topic="voice")
                seq += 1
                await asyncio.sleep(max(0.0, t0 + seq * VOICE_DT - time.perf_counter()))

        try:
            await asyncio.gather(audio(), video(), voice())
        finally:
            await room.disconnect()

    asyncio.create_task(bot())
    return web.json_response({"url": os.environ["LIVEKIT_URL"], "token": token("browser"), "room": room_name})


async def info(req):
    import aiortc
    import av
    import aiohttp
    from importlib.metadata import PackageNotFoundError, version
    try:
        lkv = {"livekit": version("livekit"), "pyjwt": version("pyjwt")}
    except PackageNotFoundError:
        lkv = None
    return web.json_response({"livekit_rtc": lkv, "region": os.environ.get("MODAL_REGION"), "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
                              "aiortc": aiortc.__version__, "av": av.__version__, "aiohttp": aiohttp.__version__,
                              "machine": os.environ.get("KAO_MACHINE", "local")})


def main():
    import logging
    if os.environ.get("KAO_ICE_DEBUG"):  # every STUN check sent/received by the server's ICE agent, in the Modal log
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
        logging.getLogger("aioice.ice").setLevel(logging.DEBUG)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8999)
    a = ap.parse_args()
    app = web.Application()
    app.router.add_get("/", lambda r: web.FileResponse(HERE / "net_probe.html"))
    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/offer", offer)
    app.router.add_get("/info", info)
    app.router.add_get("/natinfo", natinfo)
    app.router.add_post("/lk_session", lk_session)
    web.run_app(app, host=a.host, port=a.port)


if __name__ == "__main__":
    assert len(voice_packet(7)) == VOICE_BYTES and struct.unpack("<BId", voice_packet(7)[:13])[:2] == (1, 7)
    main()
