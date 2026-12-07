"""kao web app server: talk to Moshi and watch AURA-1.3B render its face live (runs on the GPU box, 3 GPUs).

Layout (3x L40S):
  main process   aiohttp + Moshi (stock bf16, loaded as bench/live_duplex.py does) alone on --moshi-device (cuda:2).
                 Paced by the caller's audio exactly as moshi-rt's server: every 80 ms of mic PCM that arrives is one
                 mimi.encode -> LMGen.step -> mimi.decode, and the agent PCM goes straight back to the browser.
  face process   AURA-1.3B, 4 denoising steps (as released), patches bf16_linear,vae_fuse_norm_silu,vae_channels_last,
                 sage_attention, torch.compile, serial warm-up at startup. DiT (bench/engine.py FaceEngine) on
                 --face-device (cuda:0); VAE decode on --vae-device (cuda:1) with its own Wan2.1 VAE instance (VAE
                 patches applied to it), fed by a worker thread on a side stream, as bench/engine.py mode "2gpu".
                 Codebook-0 tokens arrive one per Moshi frame (bench/token_features.py TokenFeatures).
                 Chunk size (--chunk): "fpb2w2" (default) = 2 latent frames per chunk, kv_window 2 = 8 video frames =
                 0.5 s (first chunk 5 frames), applied at inference by bench/aura_patches.py (AURA was trained with 1 s
                 chunks; results/chunk_test_v1.json found 0.5 s visually as stable); "base" = 1 s chunks as released.
                 Everything chunk-shaped follows cfg.vae_stride[0] * cfg.frames_per_block and cfg.fps.
                 Frame path stays on the VAE GPU: float -> uint8 there, JPEG with torchvision.io.encode_jpeg on CUDA
                 (nvjpeg; torchvision 0.23 io/image.py:227-258), CPU encode only if the CUDA encoder fails at startup.
The face is a separate process (not a thread) so its Python work never holds the GIL Moshi's 80 ms loop needs.

Before Moshi's first audio token exists (LMGen returns None for the first frames) the server still sends 80 ms of
silence and feeds the face a filler token (the codebook-0 token Moshi emitted last, or the one it emits for silence
in the warm-up), so agent audio sample s and face frame k share one timeline: frame k shows media time k / fps.
This is the convention of bench/aura_bench.py save_clip and schedule() (output frame k at k / fps).

Websocket protocol, /api/chat?token=...  (binary messages start with a kind byte; integers little endian)
  client -> server   0x01 + int16 PCM, 24 kHz mono (any length)
                     0x06 + one Opus packet, 24 kHz mono (after hello {"audio": "opus"})
                     0x05 + 8 bytes   ping; echoed back unchanged (network round trip)
                     text JSON        {"type": "hello", "audio": "opus"|"pcm", "video": "h264"|"jpeg"}  first message:
                                      voice codec both ways, face codec to the page (answered by {"type": "codec"})
                                      {"type": "ack", "r": r}  chunk r's last frame arrived (flow control)
                                      {"type": "video_level", "value": "auto" | 0..3}  see VIDEO_LEVELS
  server -> client   0x01 + int16 PCM, one 80 ms frame of Moshi's voice (silence before its first token)
                     0x07 + one Opus packet (20 ms) of Moshi's voice, instead of 0x01 when the page said opus
                     0x02 + utf-8     a piece of Moshi's text
                     0x03 + uint32 frame index k + JPEG   one face frame, media time k / fps (fps in "ready")
                     0x08 + uint32 k + uint8 is_key + H.264 Annex B access unit   one face frame when the page said
                                      h264 (app/face_codec.py): each chunk is an IDR + P frames, decodable on its own
                     0x05 + 8 bytes   ping echo
                     text JSON        {"type": "ready", ...} once; {"type": "frame", ...} per Moshi frame;
                                      {"type": "chunk", ...} per face chunk (sent before its frames)
Timing fields of "chunk" use the server wall clock relative to T0 = start of Moshi frame 0:
  tok_done_s  last token chunk r needs arrived in the face process   ready_s  chunk r's JPEG bytes on the CPU
  D_s = ready_s - r * chunk_s (as bench/live_duplex.py: how late chunk r is relative to its agent audio being generated)
  denoise_ms (DiT, cuda:0), decode_ms (VAE, cuda:1), jpeg_ms (uint8 + encode + copy), jpeg_device

Usage:  python -m app.server [--port 8998] [--token TOKEN]
"""
import argparse
import asyncio
import collections
import json
import multiprocessing as mp
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))  # app/lk_bridge.py, app/face_codec.py
PATCHES = os.environ.get("KAO_PATCHES") or "bf16_linear,vae_fuse_norm_silu,vae_channels_last,sage_attention"
SEED = 42424242  # moshi.server's seed, as bench/moshi_to_face.py
SR, FRAME, FPS = 24000, 1920, 16
MAX_CALL_S = 600  # hard cap on one call
# The page starts its playback delay here and adapts it (app/web/app.js); --start-delay overrides.
# 1 s chunks ("base"), 3x L40S, 4 steps, ref_sample_3: voice delay needed p50 2.289 s / max 2.316 s
# (results/live_duplex_l40sx3_s4_sample3.json), +0.7 s for the network. 0.5 s chunks: no live measurement yet, so the
# same conservative 3.0 s (UNVERIFIED for this chunk size; the page adapts down within ~10 s of the call).
START_DELAY_S = {"base": 3.0, "fpb2w2": 2.2}  # fpb2w2: client max 1.846 s + 0.35 s margin (results/app_smoke_20261128_1722_fpb2w2.json)
CHUNKS = ("fpb2w2", "base")


# ---------------------------------------------------------------- face process (cuda:0 DiT, cuda:1 VAE + JPEG)

def face_proc(cfg, inq, outq):
    """Owns AURA. Messages in: ("start", call) ("tok", call, token, t_wall) ("quality", q) ("stop", call) ("quit",).
    ("level", size, quality, kbps) ("codec", "h264"|"jpeg").
    Messages out: ("ready", info) ("chunk", call, dict, [(frame bytes, is_key)]) ("stopped", call) ("error", text)."""
    try:
        _face_main(cfg, inq, outq)
    except Exception as e:  # report instead of dying silently
        import traceback
        outq.put(("error", f"{e!r}\n{traceback.format_exc()}"))
        raise


def _face_main(cfg, inq, outq):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "bench"))
    import torch
    from torchvision.io import encode_jpeg

    from aura_bench import metadata
    from aura_patches import apply as apply_patches
    from engine import FaceEngine, build, make_decoder, offline_features, run
    from token_features import TokenFeatures

    torch.cuda.set_device(torch.device(cfg["device"]))
    vae_dev = torch.device(cfg["vae_device"])
    t_load = time.time()
    aura, info = build(argparse.Namespace(patches=PATCHES, compile=True, steps=cfg["steps"]))
    if cfg["chunk"] != "base":  # before any FaceEngine / KV cache / decoder exists (bench/live_duplex.py --chunk-patch)
        info.update(apply_patches(aura, [cfg["chunk"]]))
    fpc = aura.cfg.vae_stride[0] * aura.cfg.frames_per_block  # video frames per chunk
    chunk_s = fpc / aura.cfg.fps
    stand_in, dec = make_decoder(aura, vae_dev)
    if vae_dev != aura.device:  # the second VAE gets the same VAE patches (bench/engine.py 2gpu)
        info["second_vae"] = apply_patches(stand_in, [x for x in PATCHES.split(",") if x.startswith("vae_")])
    feats, _ = offline_features(aura, cfg["warm_audio"])
    t_warm = time.time()
    # warm-up / compile: serial, main thread only (bench/engine.py: torch.compile must not trace in two threads);
    # serial mode also warms the cuda:1 VAE
    run(FaceEngine(aura, cfg["image"], cfg["seed"]), feats, 5, "serial", False, stand_in, dec)
    torch.cuda.synchronize(aura.device)
    torch.cuda.synchronize(vae_dev)
    t_done = time.time()
    side = torch.cuda.Stream(device=vae_dev)
    work = queue.Queue()
    quality = [cfg["jpeg_quality"]]
    vcodec, kbps = ["jpeg"], [cfg.get("kbps", 400)]  # per call: "codec" and "level" messages from the sender
    try:
        sys.path.insert(0, str(ROOT / "app"))
        from face_codec import ChunkEncoder
        h264 = ChunkEncoder(fps=aura.cfg.fps)
    except Exception as e:  # no libx264: the page is told jpeg
        h264 = None
        print("H.264 unavailable:", repr(e), flush=True)

    out_size = [cfg.get("out_size", 0)]  # changed per call by the sender's network controller ("level" messages)

    def to_u8(video):  # [3, F, H, W] float in [-1, 1] -> [F, 3, H, W] uint8, on the VAE GPU
        x = ((video.clamp(-1, 1) + 1) * 127.5).permute(1, 0, 2, 3)
        o = out_size[0]
        if o and o < x.shape[-1]:  # smaller frames for the network; antialiased, on the GPU
            x = torch.nn.functional.interpolate(x, size=(o, o), mode="bilinear", antialias=True)
        return x.round().clamp(0, 255).to(torch.uint8).contiguous()

    def encode(u8):
        """JPEG bytes for each frame. CUDA: nvjpeg runs on its own stream, so the input must be complete (callers
        synchronize the side stream first) and the device is synchronized before the bytes are copied out."""
        if jpeg_device[0] == "cuda":
            out = encode_jpeg(list(u8), quality=quality[0])
            torch.cuda.synchronize(vae_dev)
            return [bytes(j.cpu().numpy().tobytes()) for j in out]
        return [bytes(j.numpy().tobytes()) for j in encode_jpeg(list(u8.cpu()), quality=quality[0])]

    jpeg_device, jpeg_note = ["cuda"], "torchvision.io.encode_jpeg on CUDA (nvjpeg)"
    try:  # created with cuda:1 current, from this thread; checked once on a real-size frame
        with torch.cuda.device(vae_dev):
            probe = encode(torch.zeros(2, 3, 576, 576, dtype=torch.uint8, device=vae_dev))
        assert probe[0][:2] == b"\xff\xd8" and probe[0][-2:] == b"\xff\xd9"
    except Exception as e:
        jpeg_device[0], jpeg_note = "cpu", f"CPU fallback: CUDA encode failed with {e!r}"
    print("face JPEG path:", jpeg_note, flush=True)

    def fresh():
        eng = FaceEngine(aura, cfg["image"], cfg["seed"])
        stand_in.vae.model.clear_cache()  # the cuda:1 VAE's causal feature cache
        return eng, TokenFeatures(aura.audio_features.model, aura.cfg.fps, fpc, aura.device)

    def worker():  # VAE decode + uint8 + JPEG on cuda:1, as bench/engine.py's 2gpu decode_worker
        k = {}
        while True:
            item = work.get()
            if item is None:
                return
            if item[0] == "flush":
                item[1].set()
                continue
            call, r, x0, ev, rec = item
            t = time.time()
            with torch.cuda.device(vae_dev), torch.cuda.stream(side):
                side.wait_event(ev)
                video = dec(x0.to(vae_dev, non_blocking=True), r == 0)
                # content check (a black, flat or NaN face is still "on time"): NaN count in the decoded video and the
                # mean / std of the 8-bit frames, on the GPU; read with the frames below
                nan_n = torch.isnan(video).sum()
                u8 = to_u8(video)
                px = torch.stack([u8.float().mean(), u8.float().std()])
                side.synchronize()
                t1 = time.time()
                if vcodec[0] == "raw":  # LiveKit: RGB frames as they are; LiveKit encodes them (app/lk_bridge.py)
                    jpgs = [(f, True) for f in u8.permute(0, 2, 3, 1).cpu().numpy()]
                    rec["codec"] = "raw"
                elif vcodec[0] == "h264" and h264 is not None:  # [F, 3, H, W] -> [F, H, W, 3] on the CPU, then x264
                    jpgs = h264.encode(u8.permute(0, 2, 3, 1).cpu().numpy(), kbps[0])
                    rec["codec"] = "h264"
                else:
                    jpgs = [(j, True) for j in encode(u8)]
                    rec["codec"] = "jpeg"
            rec["ready_wall"] = time.time()
            rec["nan"], rec["px_mean"], rec["px_std"] = int(nan_n), round(float(px[0]), 1), round(float(px[1]), 1)
            rec["decode_ms"] = 1e3 * (t1 - t)
            rec["jpeg_ms"] = 1e3 * (rec["ready_wall"] - t1)  # encode time, JPEG or H.264 (name kept for old logs)
            rec["jpeg_kb"] = sum(j.nbytes if hasattr(j, "nbytes") else len(j) for j, _ in jpgs) / 1024
            rec["jpeg_quality"] = quality[0]
            rec["kbps_target"] = kbps[0] if rec["codec"] == "h264" else None
            rec["first_frame"] = k.get(call, 0)
            rec["frames"] = len(jpgs)
            rec["width"], rec["height"] = int(u8.shape[3]), int(u8.shape[2])
            k[call] = rec["first_frame"] + len(jpgs)
            outq.put(("chunk", call, rec, jpgs))

    threading.Thread(target=worker, daemon=True).start()
    eng, tf = fresh()
    meta = metadata(argparse.Namespace(seed=cfg["seed"]))
    outq.put(("ready", {"patches": info, "steps": list(aura.cfg.denoising_steps), "fps": aura.fps,
                        "resolution": {"width": eng.size[0], "height": eng.size[1]}, "metadata": meta,
                        "load_s": round(t_warm - t_load, 1), "warmup_s": round(t_done - t_warm, 1),
                        "device": str(aura.device), "vae_device": str(vae_dev), "image": cfg["image"],
                        "gpu": torch.cuda.get_device_name(aura.device), "jpeg_device": jpeg_device[0],
                        "jpeg_note": jpeg_note, "jpeg_quality": quality[0], "chunk": cfg["chunk"],
                        "video_codecs": ["h264", "jpeg"] if h264 is not None else ["jpeg"],
                        "frames_per_chunk": fpc, "chunk_s": chunk_s, "kv_window": aura.cfg.kv_window,
                        "latent_frames_per_chunk": aura.cfg.frames_per_block}))
    call, r = None, 0
    backlog = collections.deque()

    def next_msg(block=True):
        if backlog:
            return backlog.popleft()
        return inq.get() if block else inq.get_nowait()

    while True:
        msg = next_msg()
        if msg[0] == "quit":
            work.put(None)
            return
        if msg[0] == "start":
            call, r = msg[1], 0
        elif msg[0] == "level":  # (frame size px, JPEG quality, H.264 kbit/s) chosen by the sender for the link
            out_size[0], quality[0] = int(msg[1]), int(min(95, max(30, msg[2])))
            if len(msg) > 3:
                kbps[0] = int(msg[3])
        elif msg[0] == "codec":  # "h264" or "jpeg" for this call (the page's hello), "raw" for LiveKit calls
            vcodec[0] = msg[1] if (msg[1] in ("jpeg", "raw") or h264 is not None) else "jpeg"
        elif msg[0] == "stop":
            done = threading.Event()
            work.put(("flush", done))
            done.wait(timeout=60)
            eng, tf = fresh()  # next call starts from a clean KV cache and VAE feature cache
            outq.put(("stopped", msg[1]))
            call = None
        elif msg[0] == "tok":
            toks = [msg] if msg[1] == call else []
            while True:  # take every token already queued in one push (they pile up while the DiT runs)
                try:
                    nxt = next_msg(block=False)
                except queue.Empty:
                    break
                if nxt[0] != "tok":
                    backlog.appendleft(nxt)
                    break
                if nxt[1] == call:
                    toks.append(nxt)
            if not toks:
                continue
            tf.push(torch.tensor([t[2] for t in toks]))
            while tf.ready(r):
                tok_done = time.time()
                x0 = eng.denoise(tf.chunk(r))
                ev = torch.cuda.Event()
                ev.record()
                ev.synchronize()
                work.put((call, r, x0, ev, {"r": r, "chunk_s": chunk_s, "tok_done_wall": tok_done,
                                            "tokens_pushed": len(toks),
                                            "denoise_ms": 1e3 * (time.time() - tok_done)}))
                r += 1


# ---------------------------------------------------------------- Moshi (main process, cuda:2)

class Moshi:
    def __init__(self, device):
        import torch
        from moshi.models import LMGen, loaders
        from moshi.run_inference import get_condition_tensors

        self.torch = torch
        self.dev = torch.device(device)
        torch.cuda.set_device(self.dev)
        torch.manual_seed(SEED)
        # KAO_MOSHI_REPO picks the voice: kyutai/moshiko-pytorch-bf16 (male, default, used in every benchmark) or
        # kyutai/moshika-pytorch-bf16 (female, same architecture)
        self.repo = os.environ.get("KAO_MOSHI_REPO") or loaders.DEFAULT_REPO
        info = loaders.CheckpointInfo.from_hf_repo(self.repo)
        self.mimi = info.get_mimi(device=self.dev)
        lm = info.get_moshi(device=self.dev, dtype=torch.bfloat16)
        cond = get_condition_tensors(info.model_type, lm, batch_size=1, cfg_coef=1.0)
        self.lm_gen = LMGen(lm, cfg_coef=1.0, condition_tensors=cond, **info.lm_gen_config)
        self.tok = info.get_text_tokenizer()
        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        self.gpu = torch.cuda.get_device_name(self.dev)
        self.silence_tok = 0
        with torch.no_grad():
            for _ in range(30):  # warm-up on silence (bench/live_duplex.py); keep the token Moshi emits for silence
                out = self.step(torch.zeros(1, 1, FRAME, device=self.dev), first=False)
                if out[2] is not None:
                    self.silence_tok = out[2]
        torch.cuda.synchronize(self.dev)
        self.reset()

    def reset(self):
        self.mimi.reset_streaming()
        self.lm_gen.reset_streaming()
        self.torch.manual_seed(SEED)

    def step(self, chunk, first):
        """One 80 ms frame -> (pcm int16 or None, text or None, codebook-0 token or None, timing dict)."""
        torch = self.torch
        with torch.no_grad():
            t0 = time.perf_counter()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ev[0].record()
            codes = self.mimi.encode(chunk)
            ev[1].record()
            if first:
                self.mimi.reset_streaming()  # as moshi.server: the first frame's encoder state is dropped
            tokens = self.lm_gen.step(codes[:, :, :1])
            ev[2].record()
            pcm, text, tok0 = None, None, None
            if tokens is not None:
                out = self.mimi.decode(tokens[:, 1:])
                ev[3].record()
                pcm = (out[0, 0].float().clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()
                tok0 = int(tokens[0, 1, 0])
                tt = int(tokens[0, 0, 0])
                if tt not in (0, 3):
                    text = self.tok.id_to_piece(tt).replace("▁", " ")
            else:
                ev[3].record()
                torch.cuda.synchronize(self.dev)
            ms = 1000 * (time.perf_counter() - t0)
        return pcm, text, tok0, {"ms": round(ms, 2), "encode": round(ev[0].elapsed_time(ev[1]), 2),
                                 "lm": round(ev[1].elapsed_time(ev[2]), 2),
                                 "decode": round(ev[2].elapsed_time(ev[3]), 2)}


MAX_VIDEO_BACKLOG = 256 * 1024  # bytes queued in the socket before face chunks are dropped
# End-to-end flow control. The page acks a chunk when its last frame arrives, so send -> ack ("ack time") is one
# transfer + one round trip. A fixed window of 2 chunks (1 s of video) and a fixed 1 s staleness rule throttled the
# video on the Jakarta link even with room to spare: ack times of 0.5-1.5 s made "inflight"/"stale" the reason for
# almost every drop (results/h264ab_20261201_2304_*.json, face.dropped_detail). Now both follow the measured ack time.
MAX_INFLIGHT_CHUNKS = 2  # the smallest window (and the old fixed one)
MAX_INFLIGHT_CAP = 5     # at most 2.5 s of 0.5 s chunks in flight (H.264 at 400 kbit/s: ~125 KB)
STALE_SLACK_S = 1.0      # a chunk unacked for longer than (path's ack time + this) means the link is behind
ACK_GUESS_S = 0.6        # ack time assumed before the first ack (Jakarta -> us-east, 2026-11-29..12-01 smokes)


def flow_limits(base_s, qdelay_s, chunk_s):
    """(chunks allowed in flight, age after which an unacked chunk counts as stale), from the smallest ack time
    seen in this call (base_s, None before the first ack) and the current queueing delay. Keeping one chunk per
    chunk_s flowing needs about base_s / chunk_s chunks in flight, plus the one being sent."""
    import math
    b = ACK_GUESS_S if base_s is None else base_s
    if qdelay_s > QDELAY_DOWN_S:  # a queue is building: one chunk at a time so the voice never waits behind two
        return 1, b + STALE_SLACK_S
    return min(MAX_INFLIGHT_CAP, max(MAX_INFLIGHT_CHUNKS, math.ceil(b / chunk_s) + 1)), b + STALE_SLACK_S
# Face video levels, (frame size px, JPEG quality, H.264 kbit/s), best first. In "auto" the sender moves between them from the
# queueing delay it sees: ack time minus send time, minus the smallest such time seen in this call (the path's base).
VIDEO_LEVELS = [(384, 65, 400), (320, 55, 300), (256, 50, 200), (192, 40, 120)]
# H.264 rates: x264 zerolatency at 384 px reaches JPEG q65's SSIM (0.963) between 252 and 404 kbit/s
# (results/codec_bitrate_384.json); smaller sizes scale with the pixel count.
QDELAY_DOWN_S, QDELAY_UP_S, CALM_ACKS = 0.45, 0.2, 6  # step down above; step up after CALM_ACKS acks in a row below
# (2026-11-29 smoke: 0.25 s stepped a healthy Jakarta->us-east link, RTT p95 665 ms, down to 192 px and never back up)
OPUS_KBPS_OUT, OPUS_KBPS_IN = 32, 24  # Moshi's voice to the page; the page's microphone (set in app.js)


class Opus:
    """Voice as Opus (libopus via PyAV), 24 kHz mono, 20 ms packets: about 3-4 KB/s instead of 48 KB/s of PCM, so a
    slow link carries the voice. encode(): Moshi PCM -> packets. decode(): one packet from the page -> float32 24 kHz."""

    def __init__(self):
        import fractions

        import av
        self.av = av
        self.enc = av.CodecContext.create("libopus", "w")
        self.enc.sample_rate, self.enc.layout, self.enc.format = SR, "mono", "s16"
        self.enc.bit_rate, self.enc.time_base = OPUS_KBPS_OUT * 1000, fractions.Fraction(1, SR)
        self.dec = av.CodecContext.create("opus", "r")
        self.dec.sample_rate, self.dec.layout = 48000, "mono"
        self.res = av.AudioResampler(format="s16", layout="mono", rate=SR)
        self.pts = 0

    def encode(self, pcm16):
        f = self.av.AudioFrame.from_ndarray(pcm16.reshape(1, -1), format="s16", layout="mono")
        f.sample_rate, f.pts = SR, self.pts
        self.pts += pcm16.shape[0]
        return [bytes(p) for p in self.enc.encode(f)]

    def decode(self, packet):
        out = []
        for fr in self.dec.decode(self.av.Packet(packet)):
            out += [r.to_ndarray().reshape(-1) for r in self.res.resample(fr)]
        x = np.concatenate(out) if out else np.zeros(0, np.int16)
        return x.astype(np.float32) / 32768

# ---------------------------------------------------------------- web

async def chat(request):
    app = request.app
    moshi: Moshi = app["moshi"]
    if app["token"] and request.query.get("token") != app["token"]:
        return web.Response(status=403, text="bad token")
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 22)
    await ws.prepare(request)
    if app["lock"].locked():
        await ws.send_str(json.dumps({"type": "busy"}))
        await ws.close()
        return ws
    async with app["lock"]:
        torch = moshi.torch
        st = app["st"]  # mutable per-server state (aiohttp forbids changing the app mapping once started)
        st["call"] += 1
        call = st["call"]
        outbox = asyncio.Queue()
        st["active"] = (call, outbox)
        t0_holder = [None]
        moshi.reset()
        app["face_in"].put(("start", call))

        transport = request.transport
        dropped = [0]
        acked, last_sent = [-1], [-1]  # end-to-end flow control: the page acks each chunk once all its frames arrived
        sent_at = {}  # chunk r -> time its bytes were handed to the socket
        net = {"auto": True, "level": 0, "base": None, "qdelay": 0.0, "calm": 0, "changed": 0.0, "codec": "pcm",
               "video": "jpeg", "flow": "adaptive"}
        opus = [None]
        # One writer owns the socket. Voice, text, pings and stats (hi) always go before face video (lo), and nothing
        # else ever awaits the network: an awaited send_bytes in the Moshi loop blocked reading the microphone on a
        # slow link, so Moshi fell behind and the face with it (server D 2.7 s, smoke 2026-11-29 13:31).
        hi, lo, wake = collections.deque(), collections.deque(), asyncio.Event()

        def out(m, video=False):
            (lo if video else hi).append(m)
            wake.set()

        async def writer():
            while not ws.closed:
                if hi:
                    m = hi.popleft()
                elif lo:
                    m = lo.popleft()
                else:
                    wake.clear()
                    await wake.wait()
                    continue
                if isinstance(m, str):
                    await ws.send_str(m)
                else:
                    await ws.send_bytes(m)

        def set_level(lv, why):
            lv = max(0, min(len(VIDEO_LEVELS) - 1, lv))
            if lv == net["level"]:
                return
            net["level"], net["changed"], net["calm"] = lv, time.time(), 0
            size, q, kb = VIDEO_LEVELS[lv]
            app["face_in"].put(("level", size, q, kb))
            out(json.dumps({"type": "video_level", "level": lv, "size": size, "jpeg_quality": q, "kbps": kb,
                            "codec": net["video"], "why": why,
                            "qdelay_ms": round(1e3 * net["qdelay"])}))

        def on_ack(r):
            acked[0] = max(acked[0], r)
            t = sent_at.pop(r, None)
            for k in [k for k in sent_at if k < r]:
                sent_at.pop(k)
            if t is None:
                return
            d = time.time() - t  # transfer + one-way latency + any queue in front of it
            net["base"] = d if net["base"] is None else min(net["base"], d)
            net["qdelay"] = d - net["base"]
            if not net["auto"]:
                return
            now = time.time()
            if net["qdelay"] > QDELAY_DOWN_S and now - net["changed"] > 1.0:
                set_level(net["level"] + 1, "queue building")
            elif net["qdelay"] < QDELAY_UP_S:
                net["calm"] += 1
                if net["calm"] >= CALM_ACKS and now - net["changed"] > 3.0:
                    set_level(net["level"] - 1, "link has room")
            else:
                net["calm"] = 0

        app["face_in"].put(("codec", "jpeg"))  # until the page's hello asks for h264
        app["face_in"].put(("level",) + VIDEO_LEVELS[0])  # every call starts at the best level

        async def sender():  # face chunks -> browser, stamped relative to Moshi frame 0
            while True:
                rec, jpgs = await outbox.get()
                t0 = t0_holder[0]
                if t0 is None or ws.closed:
                    continue
                # Audio must never wait behind video: if the socket's send buffer is backed up (slow link), drop this
                # face chunk (the face skips ahead) instead of queueing more bytes in front of Moshi's audio.
                backlog = transport.get_write_buffer_size() if transport is not None else 0
                inflight = last_sent[0] - acked[0]  # chunks sent but not yet fully received by the page
                oldest = min(sent_at.values()) if sent_at else None
                if net["flow"] == "fixed":  # the old rule, for A/B tests (hello {"flow": "fixed"})
                    max_inflight, stale_after = (1 if net["qdelay"] > QDELAY_DOWN_S else MAX_INFLIGHT_CHUNKS), 1.0
                else:
                    max_inflight, stale_after = flow_limits(net["base"], net["qdelay"], rec["chunk_s"])
                stale = oldest is not None and time.time() - oldest > stale_after
                if stale and net["auto"]:
                    set_level(net["level"] + 1, f"chunk unacked for over {stale_after:.1f} s")
                # a queue is building: keep at most one chunk in flight so the voice never waits behind two
                if (backlog > MAX_VIDEO_BACKLOG or inflight >= max_inflight or stale
                        or not outbox.empty() or lo):
                    dropped[0] += 1
                    why = [w for w, c in (("backlog", backlog > MAX_VIDEO_BACKLOG), ("inflight", inflight >= max_inflight),
                                          ("stale", stale), ("face_ahead", not outbox.empty()), ("video_queued", bool(lo))) if c]
                    out(json.dumps({"type": "dropped", "r": rec["r"], "frames": rec["frames"], "why": why,
                                    "max_inflight": max_inflight, "qdelay_ms": round(1e3 * net["qdelay"]),
                                    "backlog_kb": round(backlog / 1024, 1), "inflight": inflight, "total": dropped[0]}))
                    continue
                last_sent[0] = rec["r"]
                r = rec["r"]
                sent_at[r] = time.time()
                msg = {"type": "chunk", "r": r, "first_frame": rec["first_frame"], "frames": rec["frames"],
                       "tok_done_s": round(rec["tok_done_wall"] - t0, 4), "ready_s": round(rec["ready_wall"] - t0, 4),
                       "chunk_s": rec["chunk_s"], "D_s": round(rec["ready_wall"] - (t0 + r * rec["chunk_s"]), 4),
                       "tokens_to_frames_s": round(rec["ready_wall"] - rec["tok_done_wall"], 4),
                       "denoise_ms": round(rec["denoise_ms"], 1), "decode_ms": round(rec["decode_ms"], 1),
                       "jpeg_ms": round(rec["jpeg_ms"], 1), "jpeg_kb": round(rec["jpeg_kb"], 1),
                       "jpeg_quality": rec["jpeg_quality"], "tokens_pushed": rec["tokens_pushed"],
                       "codec": rec.get("codec", "jpeg"), "kbps_target": rec.get("kbps_target"),
                       "nan": rec.get("nan"), "px_mean": rec.get("px_mean"), "px_std": rec.get("px_std"),
                       "width": rec["width"], "height": rec["height"], "level": net["level"],
                       "qdelay_ms": round(1e3 * net["qdelay"])}
                out(json.dumps(msg), video=True)
                for i, (j, key) in enumerate(jpgs):
                    k = struct.pack("<I", rec["first_frame"] + i)
                    out((b"\x08" + k + (b"\x01" if key else b"\x00") + j) if rec.get("codec") == "h264"
                        else (b"\x03" + k + j), video=True)

        send_task = asyncio.create_task(sender())
        write_task = asyncio.create_task(writer())
        try:
            out(json.dumps({"type": "ready", **app["info"]}))
            buf = np.zeros(0, dtype=np.float32)
            first, n, last_tok = True, 0, moshi.silence_tok
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    try:
                        m = json.loads(msg.data)
                        if m.get("type") == "ack":
                            on_ack(int(m["r"]))
                        elif m.get("type") == "hello":
                            if m.get("audio") == "opus":
                                try:
                                    opus[0] = Opus()
                                    net["codec"] = "opus"
                                except Exception as e:  # PyAV missing: stay on PCM, the page follows "codec"
                                    print("opus unavailable:", repr(e), flush=True)
                            if m.get("video") == "h264" and "h264" in app["info"]["face"].get("video_codecs", []):
                                net["video"] = "h264"
                                app["face_in"].put(("codec", "h264"))
                            if m.get("flow") == "fixed":
                                net["flow"] = "fixed"
                            out(json.dumps({"type": "codec", "audio": net["codec"], "video": net["video"], "flow": net["flow"]}))
                        elif m.get("type") == "video_level":
                            v = m.get("value")
                            net["auto"] = v == "auto"
                            if not net["auto"]:
                                set_level(int(v), "set by hand")
                    except (ValueError, KeyError, TypeError):
                        pass
                    continue
                if msg.type != web.WSMsgType.BINARY or not msg.data:
                    continue
                kind, payload = msg.data[0], msg.data[1:]
                if kind == 0x05:
                    out(b"\x05" + bytes(payload))
                    continue
                if kind == 0x06 and opus[0] is not None:
                    x = opus[0].decode(bytes(payload))
                elif kind == 0x01:
                    x = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768
                else:
                    continue
                buf = np.concatenate([buf, x])
                while buf.shape[0] >= FRAME:
                    chunk = torch.from_numpy(buf[:FRAME].copy()).to(moshi.dev)[None, None]
                    buf = buf[FRAME:]
                    if first:
                        t0_holder[0] = time.time()
                    pcm, text, tok0, timing = moshi.step(chunk, first)
                    first = False
                    n += 1
                    last_tok = tok0 if tok0 is not None else last_tok  # pre-speech: filler keeps the face fed
                    app["face_in"].put(("tok", call, last_tok, time.time()))
                    pcm = pcm if pcm is not None else np.zeros(FRAME, np.int16)
                    if opus[0] is not None:
                        for pk in opus[0].encode(pcm):
                            out(b"\x07" + pk)
                    else:
                        out(b"\x01" + pcm.tobytes())
                    if text:
                        out(b"\x02" + text.encode("utf-8"))
                    out(json.dumps({"type": "frame", "n": n, "speech": tok0 is not None, **timing}))
                if t0_holder[0] and time.time() - t0_holder[0] > MAX_CALL_S:
                    out(json.dumps({"type": "limit", "max_call_s": MAX_CALL_S}))
                    await asyncio.sleep(0.5)  # let the writer deliver it
                    break
        finally:
            st["active"] = None
            send_task.cancel()
            write_task.cancel()
            app["face_in"].put(("stop", call))
            if not ws.closed:
                await ws.close()
            # the next call waits for the face to reset (lock still held)
            stopped = app["stopped"]
            await asyncio.get_running_loop().run_in_executor(None, stopped.wait, 60)
            stopped.clear()
    return ws


LK_HOLD_S = 1.2  # LiveKit: starting server hold; one H100 without Sage had D p50 0.90-0.93, p95 ~1.14 s
# (results/ab_20261202_0026); the scheduler raises it if a face frame comes later (app/lk_bridge.py Scheduler.face)


async def lk_session(request):
    """POST /api/lk_session?token=...: start a call in a fresh LiveKit room and return the browser's token. The call
    itself runs in lk_chat (same Moshi loop and face process as chat(), transport app/lk_bridge.py)."""
    app = request.app
    if app["token"] and request.query.get("token") != app["token"]:
        return web.Response(status=403, text="bad token")
    if app["lock"].locked():
        return web.json_response({"error": "busy"}, status=409)
    if not os.environ.get("LIVEKIT_URL"):
        return web.json_response({"error": "no LiveKit credentials"}, status=503)
    from lk_bridge import token
    room = f"kao-{int(time.time() * 1000)}"
    hold = float(request.query.get("hold", LK_HOLD_S))
    asyncio.create_task(lk_chat(app, room, hold))
    return web.json_response({"url": os.environ["LIVEKIT_URL"], "token": token("browser", room), "room": room,
                              "hold_s": hold})


async def lk_chat(app, room, hold):
    from lk_bridge import LiveKitCall
    moshi: Moshi = app["moshi"]
    async with app["lock"]:
        torch = moshi.torch
        st = app["st"]
        st["call"] += 1
        call_id = st["call"]
        outbox = asyncio.Queue()
        st["active"] = (call_id, outbox)
        moshi.reset()
        app["face_in"].put(("start", call_id))
        app["face_in"].put(("codec", "raw"))
        app["face_in"].put(("level",) + VIDEO_LEVELS[0])
        call = LiveKitCall(room, VIDEO_LEVELS[0][0], app["info"]["fps"], hold)
        tasks, chunk_D, moshi_ms, px = [], [], [], []
        try:
            if not await call.start():
                print("lk: caller never joined", room, flush=True)
                return
            tasks.append(asyncio.create_task(call.sched.run()))

            async def faces():  # face process -> scheduler (frame k at T0 + k/fps + hold)
                while True:
                    rec, frames = await outbox.get()
                    if call.sched.t0 is None:
                        continue
                    chunk_D.append(round(rec["ready_wall"] - (t_wall0[0] + rec["r"] * rec["chunk_s"]), 4))
                    px.append((rec.get("nan", 0), rec.get("px_std")))  # content check, as in chat()
                    for i, (f, _) in enumerate(frames):
                        call.sched.face(rec["first_frame"] + i, f)
            t_wall0 = [None]
            tasks.append(asyncio.create_task(faces()))
            await call.event({"type": "ready", **app["info"], "transport": "lk", "hold_s": hold})
            n, last_tok, last_stats, first = 0, moshi.silence_tok, time.time(), True
            while not call.caller_left.is_set():
                try:
                    pcm_in = await asyncio.wait_for(call.mic.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                x = torch.from_numpy(pcm_in.astype(np.float32) / 32768).to(moshi.dev)[None, None]
                if first:
                    t_wall0[0] = time.time()
                    call.sched.set_t0(time.perf_counter())
                # Moshi's ~40 ms of GPU work runs on its own thread: run inline, it blocked this event loop and so the
                # publish scheduler, which sent voice up to 46 ms late in bursts (results/lkab_20261202_0047; browser
                # jitter buffer 183-448 ms, video freezes 2.3-7.3 s per 30 s call)
                pcm, text, tok0, timing = await asyncio.get_running_loop().run_in_executor(
                    app["moshi_exec"], moshi.step, x, first)
                first = False
                last_tok = tok0 if tok0 is not None else last_tok
                app["face_in"].put(("tok", call_id, last_tok, time.time()))
                call.sched.voice(n, pcm if pcm is not None else np.zeros(FRAME, np.int16))
                n += 1
                moshi_ms.append(timing["ms"])
                if text:
                    await call.event({"type": "text", "text": text})
                if time.time() - last_stats > 1.0:
                    last_stats = time.time()
                    await call.event({"type": "frames", "ms": moshi_ms})
                    moshi_ms = []
                    d = sorted(chunk_D)
                    await call.event({"type": "stats", **call.sched.summary(),
                                      "server_D_p50_s": d[len(d) // 2] if d else None, "server_D_max_s": d[-1] if d else None,
                                      "chunks": len(d), "face_nan_chunks": sum(1 for a, _ in px if a),
                                      "face_px_std_min": min((b for _, b in px[1:] if b is not None), default=None)})
                if n * FRAME / SR > MAX_CALL_S:
                    await call.event({"type": "limit", "max_call_s": MAX_CALL_S})
                    break
        finally:
            st["active"] = None
            for t in tasks:
                t.cancel()
            app["face_in"].put(("stop", call_id))
            await call.close()
            stopped = app["stopped"]
            await asyncio.get_running_loop().run_in_executor(None, stopped.wait, 60)
            stopped.clear()


def forward(app, loop):
    """Thread: face process output -> the active call's outbox (other calls' leftovers are dropped)."""
    outq = app["face_out"]
    while True:
        msg = outq.get()
        if msg[0] == "chunk":
            active = app["st"]["active"]
            if active and active[0] == msg[1]:
                loop.call_soon_threadsafe(active[1].put_nowait, (msg[2], msg[3]))
        elif msg[0] == "stopped":
            app["stopped"].set()
        elif msg[0] == "error":
            print("face process error:", msg[1], flush=True)


@web.middleware
async def no_cache(request, handler):
    resp = await handler(request)
    if not request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


def make_app(moshi, info, token, face_in, face_out):
    app = web.Application(middlewares=[no_cache])
    from concurrent.futures import ThreadPoolExecutor
    app.update(moshi_exec=ThreadPoolExecutor(1, thread_name_prefix="moshi"))  # LiveKit calls: Moshi off the event loop
    app.update(moshi=moshi, info=info, token=token, face_in=face_in, face_out=face_out, st={"call": 0, "active": None},
               lock=asyncio.Lock(), stopped=threading.Event())

    async def on_start(app):
        threading.Thread(target=forward, args=(app, asyncio.get_running_loop()), daemon=True).start()

    app.on_startup.append(on_start)
    app.router.add_get("/api/chat", chat)
    app.router.add_post("/api/lk_session", lk_session)
    app.router.add_get("/api/health", lambda r: web.json_response(
        {"ok": True, "busy": app["lock"].locked(), "moshi_gpu": info["moshi"]["gpu"], "face_gpu": info["face"]["gpu"]}))
    app.router.add_get("/", lambda r: web.FileResponse(WEB / "index.html"))
    app.router.add_static("/", WEB)
    return app


def server_info(moshi, face, args):
    from importlib.metadata import version

    def ver(p):
        try:
            return version(p)
        except Exception:
            return None
    import torch
    return {"moshi": {"gpu": moshi.gpu, "device": str(moshi.dev), "config": f"stock bf16 ({moshi.repo})",
                      "frame_ms": 80, "sample_rate": SR, "seed": SEED},
            "face": face, "fps": face["fps"], "start_delay_s": args.start_delay or START_DELAY_S[args.chunk],
            "machine": os.environ.get("KAO_MACHINE", "unknown"), "kao_git": os.environ.get("KAO_GIT", "unknown"),
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "moshi": ver("moshi"),
                         "aura": ver("aura"), "torchvision": ver("torchvision"), "aiohttp": ver("aiohttp"),
                         "sageattention": ver("sageattention")},
            "command": " ".join(sys.argv), "image": args.image}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8998)
    ap.add_argument("--token", default=os.environ.get("KAO_TOKEN", ""))
    ap.add_argument("--moshi-device", default="cuda:2")
    ap.add_argument("--face-device", default="cuda:0", help="AURA DiT")
    ap.add_argument("--vae-device", default="cuda:1", help="AURA VAE decode + JPEG")
    ap.add_argument("--steps", type=int, choices=[2, 3, 4], default=4)
    ap.add_argument("--chunk", choices=CHUNKS, default="fpb2w2", help="fpb2w2 = 0.5 s chunks, base = 1 s (as released)")
    ap.add_argument("--start-delay", type=float, default=0.0, help="page's starting playback delay (0 = per chunk size)")
    ap.add_argument("--image", default="media/ref_sample_3.png")
    ap.add_argument("--warm-audio", default="media/clip1.wav")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jpeg-quality", type=int, default=65)
    ap.add_argument("--out-size", type=int, default=384, help="face frames are downscaled to this size before JPEG")
    args = ap.parse_args()
    os.chdir(ROOT)
    ctx = mp.get_context("spawn")
    face_in, face_out = ctx.Queue(), ctx.Queue()
    cfg = {"device": args.face_device, "vae_device": args.vae_device, "chunk": args.chunk, "steps": args.steps, "image": args.image, "warm_audio": args.warm_audio,
           "seed": args.seed, "jpeg_quality": args.jpeg_quality, "out_size": args.out_size}
    t = time.time()
    proc = ctx.Process(target=face_proc, args=(cfg, face_in, face_out), daemon=True)
    proc.start()  # face loads and compiles while Moshi loads here
    print("loading Moshi ...", flush=True)
    moshi = Moshi(args.moshi_device)
    print(f"Moshi ready on {moshi.gpu} ({time.time() - t:.0f} s); waiting for the face ...", flush=True)
    msg = face_out.get(timeout=1200)
    if msg[0] != "ready":
        print("face process failed:", msg[1], flush=True)
        sys.exit(1)
    face = msg[1]
    print(f"face ready (chunk {face['chunk']} = {face['chunk_s']} s, DiT {face['device']}, VAE {face['vae_device']}, "
          f"JPEG {face['jpeg_device']}): load {face['load_s']} s, warm-up {face['warmup_s']} s "
          f"({time.time() - t:.0f} s total)", flush=True)
    web.run_app(make_app(moshi, server_info(moshi, face, args), args.token, face_in, face_out),
                host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    if "--check" in sys.argv:  # CPU-only protocol self-check (no model): python -m app.server --check
        hdr = b"\x03" + struct.pack("<I", 70000)
        assert hdr[0] == 3 and struct.unpack("<I", hdr[1:5])[0] == 70000 and len(hdr) == 5
        assert FRAME == SR * 80 // 1000 and FRAME / SR * 12.5 == 1.0  # one Moshi frame = one 12.5 Hz token
        assert START_DELAY_S["base"] >= 2.316  # above the server-side max of results/live_duplex_l40sx3_s4_sample3.json
        assert set(START_DELAY_S) == set(CHUNKS)
        # flow window: old behaviour on a fast path, wider on a slow one, one chunk while a queue builds
        assert flow_limits(0.3, 0.0, 0.5) == (2, 1.3) and flow_limits(None, 0.0, 0.5)[0] == 3
        assert flow_limits(1.3, 0.0, 0.5)[0] == 4 and flow_limits(5.0, 0.0, 0.5)[0] == MAX_INFLIGHT_CAP
        assert flow_limits(1.3, QDELAY_DOWN_S + 0.1, 0.5)[0] == 1
        assert all(len(v) == 3 and v[2] > 0 for v in VIDEO_LEVELS) and [v[0] for v in VIDEO_LEVELS] == sorted(
            [v[0] for v in VIDEO_LEVELS], reverse=True)
        h = b"\x08" + struct.pack("<I", 5) + b"\x01" + b"\x00\x00\x00\x01\x67"
        assert h[0] == 8 and struct.unpack("<I", h[1:5])[0] == 5 and h[5] == 1 and h[6:10] == b"\x00\x00\x00\x01"
        print("ok")
    else:
        main()
