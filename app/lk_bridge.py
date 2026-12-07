"""LiveKit transport for kao: the server holds voice and face on one media clock and publishes them as real-time
WebRTC tracks, so the browser plays them in sync without its own big delay (design: docs/research/livekit_app.md).

Why: Arya's home network drops UDP to cloud hosts on high ports, so direct WebRTC from Modal fails, while LiveKit
Cloud connects through a nearby edge (results/net_probe_livekit_shakedown.json, results/net_probe_20261201_home_lk.json).
Over the websocket the page must hold the voice by D = server face lag + network jitter (1.2-1.5 s in calls);
here the server holds by H = server face lag only, and WebRTC's jitter buffers absorb the network.

Media timeline: voice frame n (80 ms, 24 kHz) covers media time [n*0.08, n*0.08 + 0.08) and face frame k shows media
time k / fps, both from T0 = start of Moshi frame 0 (as app/server.py). The scheduler publishes voice frame n at
T0 + n*0.08 + H and face frame k at T0 + k/fps + H. A face frame that is not ready by its time is skipped (the video
holds the last frame); the voice never waits.

Tokens are HS256 JWTs signed here (docs.livekit.io tokens & grants: iss = API key, sub = identity, video.roomJoin,
video.room). livekit-api is not used: it requires aiohttp >= 3.14.3, which broke websockets behind Modal's proxy.

Self-check (no network):  .venv/bin/python app/lk_bridge.py
"""
import asyncio
import heapq
import itertools
import json
import os
import time

import numpy as np

SR, FRAME = 24000, 1920  # Moshi: 24 kHz, 80 ms frames


def token(identity, room, ttl_s=3600, key=None, secret=None):
    import jwt
    t = int(time.time())
    claims = {"iss": key or os.environ["LIVEKIT_API_KEY"], "sub": identity, "nbf": t - 10, "exp": t + ttl_s,
              "video": {"roomJoin": True, "room": room}}
    return jwt.encode(claims, secret or os.environ["LIVEKIT_API_SECRET"], algorithm="HS256")


class Scheduler:
    """Publishes voice and face at media time + hold. `pub_audio(pcm16)` and `pub_video(rgb, ts_us)` do the actual
    publishing (LiveKit sources, or fakes in the self-check). Counts face frames that missed their time."""

    def __init__(self, hold_s, fps, pub_audio, pub_video, clock=time.perf_counter):
        self.hold, self.fps, self.clock = hold_s, fps, clock
        self.pub_audio, self.pub_video = pub_audio, pub_video
        self.t0 = None
        self.heap, self.seq, self.wake = [], itertools.count(), asyncio.Event()
        self.stats = {"voice_sent": 0, "face_sent": 0, "face_late": 0, "face_late_ms": [], "voice_late_ms": []}
        self.last_face = -1

    def set_t0(self, t0):
        self.t0 = t0

    def due(self, media_s):
        return self.t0 + media_s + self.hold

    def voice(self, n, pcm16):
        heapq.heappush(self.heap, (self.due(n * FRAME / SR), next(self.seq), "a", n, pcm16))
        self.wake.set()

    HOLD_MAX_S, HOLD_SLACK_S = 3.0, 0.05

    def face(self, k, rgb):
        # A frame that arrives after its slot means the hold is shorter than the face's real lag: raise the hold to
        # the lag seen + a little (capped). Items already queued keep their times, so the voice gets one short gap
        # instead of the face freezing for the rest of the call.
        lag = self.clock() - (self.t0 + k / self.fps)
        if lag + self.HOLD_SLACK_S > self.hold and self.hold < self.HOLD_MAX_S:
            old, self.hold = self.hold, min(self.HOLD_MAX_S, lag + self.HOLD_SLACK_S)
            self.stats.setdefault("hold_raised", []).append([round(old, 3), round(self.hold, 3)])
        heapq.heappush(self.heap, (self.due(k / self.fps), next(self.seq), "v", k, rgb))
        self.wake.set()

    async def run(self):
        while True:
            if not self.heap:
                self.wake.clear()
                await self.wake.wait()
                continue
            due = self.heap[0][0]
            now = self.clock()
            if due > now:
                self.wake.clear()
                try:  # sleep until due, or until something earlier arrives
                    await asyncio.wait_for(self.wake.wait(), timeout=due - now)
                except asyncio.TimeoutError:
                    pass
                continue
            _, _, kind, i, x = heapq.heappop(self.heap)
            late_ms = 1000 * (self.clock() - due)
            if kind == "a":
                self.stats["voice_sent"] += 1
                self.stats["voice_late_ms"].append(round(late_ms, 1))
                await self.pub_audio(x)
            else:
                if late_ms > 1000 / self.fps or i <= self.last_face:  # missed its slot: skip, the video holds
                    self.stats["face_late"] += 1
                    self.stats["face_late_ms"].append(round(late_ms, 1))
                    continue
                self.last_face = i
                self.stats["face_sent"] += 1
                self.pub_video(x, int(1e6 * (self.t0 + i / self.fps)))

    def summary(self):
        v = np.asarray(self.stats["voice_late_ms"] or [0.0])
        return {"hold_s": round(self.hold, 3), "hold_raised": self.stats.get("hold_raised", []),
                "voice_sent": self.stats["voice_sent"], "face_sent": self.stats["face_sent"],
                "face_late": self.stats["face_late"], "voice_publish_late_ms_p99": round(float(np.percentile(v, 99)), 1),
                "voice_publish_late_ms_max": round(float(v.max()), 1)}


class LiveKitCall:
    """One call in a LiveKit room as participant "kao": publishes voice (24 kHz mono) and face (size x size) tracks,
    yields the caller's microphone as 80 ms int16 frames at 24 kHz, and sends JSON events on topic "events"."""

    def __init__(self, room_name, size, fps, hold_s, url=None, dtx=True):
        self.room_name, self.size, self.fps, self.hold = room_name, size, fps, hold_s
        self.dtx = dtx  # Opus discontinuous transmission (no packets in silence); False sends a steady packet stream
        self.url = url or os.environ["LIVEKIT_URL"]
        self.room = None
        self.sched = None
        self.mic = asyncio.Queue()
        self.caller_left = asyncio.Event()

    async def start(self, wait_caller_s=60):
        from livekit import rtc
        self.rtc = rtc
        self.room = rtc.Room()
        self.asrc = rtc.AudioSource(SR, 1, queue_size_ms=200)
        self.vsrc = rtc.VideoSource(self.size, self.size)

        @self.room.on("track_subscribed")
        def _on_track(track, pub, participant):
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                asyncio.ensure_future(self._read_mic(track))

        @self.room.on("participant_disconnected")
        def _on_left(participant):
            self.caller_left.set()

        await self.room.connect(self.url, token("kao", self.room_name))
        await self.room.local_participant.publish_track(
            rtc.LocalAudioTrack.create_audio_track("voice", self.asrc),
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE, dtx=self.dtx))
        await self.room.local_participant.publish_track(
            rtc.LocalVideoTrack.create_video_track("face", self.vsrc),
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA, simulcast=False,
                                    video_codec=rtc.VideoCodec.VP8,
                                    video_encoding=rtc.VideoEncoding(max_framerate=self.fps, max_bitrate=600_000)))
        self.sched = Scheduler(self.hold, self.fps, self._pub_audio, self._pub_video)
        t = time.time()
        while not self.room.remote_participants and time.time() - t < wait_caller_s:
            await asyncio.sleep(0.05)
        return bool(self.room.remote_participants)

    async def _read_mic(self, track):
        stream = self.rtc.AudioStream.from_track(track=track, sample_rate=SR, num_channels=1, frame_size_ms=80)
        async for ev in stream:
            await self.mic.put(np.frombuffer(bytes(ev.frame.data), dtype=np.int16).copy())

    async def _pub_audio(self, pcm16):
        f = self.rtc.AudioFrame(pcm16.astype(np.int16).tobytes(), SR, 1, len(pcm16))
        await self.asrc.capture_frame(f)

    def _pub_video(self, rgb, ts_us):
        h, w = rgb.shape[:2]
        rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2) if rgb.shape[2] == 3 else rgb
        self.vsrc.capture_frame(self.rtc.VideoFrame(w, h, self.rtc.VideoBufferType.RGBA, rgba.tobytes()),
                                timestamp_us=ts_us)

    async def event(self, obj):
        try:
            await self.room.local_participant.publish_data(json.dumps(obj), reliable=True, topic="events")
        except Exception:  # noqa: BLE001  (the caller may have left)
            pass

    async def close(self):
        if self.room is not None:
            await self.room.disconnect()


if __name__ == "__main__":
    # Scheduler self-check with a fake clock: voice and face published at media time + hold, late face skipped
    async def check():
        now = [100.0]
        pubs = []

        async def pa(pcm):
            pubs.append(("a", now[0]))

        def pv(rgb, ts):
            pubs.append(("v", now[0]))
        s = Scheduler(1.0, 16, pa, pv, clock=lambda: now[0])
        s.set_t0(100.0)
        task = asyncio.create_task(s.run())
        s.voice(0, np.zeros(FRAME, np.int16))
        s.face(0, np.zeros((4, 4, 3), np.uint8))
        s.face(1, np.zeros((4, 4, 3), np.uint8))
        await asyncio.sleep(0.01)
        assert pubs == [], "nothing before T0 + hold"
        now[0] = 101.0
        s.wake.set()
        await asyncio.sleep(0.01)
        assert [k for k, _ in pubs] == ["a", "v"], pubs  # voice 0 and face 0 due at 101.0
        now[0] = 101.0 + 1 / 16 + 0.5  # face 1 due at 101.0625, now 0.5 s late: skipped
        s.wake.set()
        await asyncio.sleep(0.01)
        assert s.stats["face_late"] == 1 and s.stats["face_sent"] == 1
        # face frame 40 arrives 1.4 s after its media time (> hold 1.0 + slack): hold rises to 1.45
        now[0] = 100.0 + 40 / 16 + 1.4
        s.face(40, np.zeros((4, 4, 3), np.uint8))
        assert abs(s.hold - 1.45) < 1e-9 and s.stats["hold_raised"] == [[1.0, 1.45]], s.stats
        task.cancel()
        tok = token("browser", "r1", key="APIabc", secret="s" * 32)
        import jwt
        c = jwt.decode(tok, "s" * 32, algorithms=["HS256"])
        assert c["iss"] == "APIabc" and c["sub"] == "browser" and c["video"] == {"roomJoin": True, "room": "r1"}
        print("ok", s.summary())
    asyncio.run(check())
