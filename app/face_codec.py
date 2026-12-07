"""Face video as H.264 instead of one JPEG per frame (app/server.py and app/mock_server.py use this).

Why: at the same image quality H.264 needs 4-6x fewer bits than JPEG q65 for AURA's talking face
(results/codec_bitrate_384.json: JPEG q65 1556 kbit/s SSIM 0.963; x264 zerolatency SSIM 0.958 at 252 and 0.967 at 404
kbit/s), and on the Jakarta link the face video's bitrate is what makes Moshi's voice late
(results/net_probe_20261201_home_lk.json: voice p99 245/229 ms with 1.9 Mbit/s of video vs 108/51 ms with 0.4 Mbit/s
on one websocket).

Each face chunk (8 frames = 0.5 s) is encoded by a fresh encoder into one closed group of pictures: an IDR frame
(with SPS/PPS in band, Annex B) followed by P frames, no B frames. So any chunk decodes on its own: the server can drop
chunks or change size/bitrate between chunks (VIDEO_LEVELS) and the page never sees a broken reference. x264 with
preset veryfast + tune zerolatency + constrained baseline profile, CBR-like VBV at the level's bitrate.

    enc = ChunkEncoder()                         # raises if libx264 is missing
    frames = enc.encode(u8_frames, kbps=400)     # u8_frames: [F, H, W, 3] uint8 RGB -> [(bytes, is_key), ...]

Self-check (CPU only, no model):  .venv/bin/python app/face_codec.py
"""
import fractions
import time

import numpy as np

FPS = 16


class ChunkEncoder:
    def __init__(self, fps=FPS):
        import av
        self.av, self.fps = av, fps
        if "libx264" not in av.codecs_available:
            raise RuntimeError("PyAV has no libx264")

    def _open(self, w, h, kbps, n):
        c = self.av.CodecContext.create("libx264", "w")
        c.width, c.height, c.pix_fmt = w, h, "yuv420p"
        c.time_base, c.framerate = fractions.Fraction(1, self.fps), self.fps
        c.bit_rate, c.gop_size, c.max_b_frames = int(kbps * 1000), n, 0
        # bufsize = half a second of bits: the encoder keeps each 0.5 s chunk near the level's bitrate
        c.options = {"preset": "veryfast", "tune": "zerolatency", "profile": "baseline", "keyint_min": str(n),
                     "maxrate": f"{int(kbps)}k", "bufsize": f"{int(kbps // 2)}k", "sc_threshold": "0"}
        c.open()
        return c

    def encode(self, u8, kbps):
        """u8: [F, H, W, 3] uint8 RGB (numpy). Returns one (Annex B bytes, is_key) per frame, first one is_key."""
        n, h, w = u8.shape[0], u8.shape[1], u8.shape[2]
        c = self._open(w, h, kbps, n)
        out = []
        for i in range(n):
            f = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(u8[i]), format="rgb24").reformat(format="yuv420p")
            f.pts = i
            out += [(bytes(p), bool(p.is_keyframe)) for p in c.encode(f)]
        out += [(bytes(p), bool(p.is_keyframe)) for p in c.encode(None)]
        return out


def codec_string(annexb):
    """WebCodecs codec string ("avc1.PPCCLL") from the SPS in an Annex B keyframe (what the page computes too)."""
    i = annexb.find(b"\x00\x00\x01\x67")
    if i < 0:
        return None
    sps = annexb[i + 4:i + 7]
    return "avc1." + sps.hex()


if __name__ == "__main__":
    import av
    enc = ChunkEncoder()
    rng = np.random.default_rng(0)
    # a smooth moving pattern (closer to a face than noise) at the four sizes of app/server.py VIDEO_LEVELS
    for size, kbps in ((384, 400), (320, 300), (256, 200), (192, 120)):
        y, x = np.mgrid[0:size, 0:size] / size
        frames = np.stack([np.stack([128 + 100 * np.sin(6 * x + 0.3 * k), 128 + 100 * np.cos(5 * y - 0.2 * k),
                                     128 + 60 * np.sin(4 * (x + y) + 0.1 * k)], -1) for k in range(8)]).astype(np.uint8)
        frames = np.clip(frames.astype(int) + rng.integers(-3, 4, frames.shape), 0, 255).astype(np.uint8)
        t = time.perf_counter()
        pk = enc.encode(frames, kbps)
        ms = 1000 * (time.perf_counter() - t)
        assert len(pk) == 8 and pk[0][1] and not any(k for _, k in pk[1:]), "one IDR then 7 P frames"
        assert pk[0][0][:4] == b"\x00\x00\x00\x01", "Annex B start code"
        cs = codec_string(pk[0][0])
        assert cs and cs.startswith("avc1.42"), f"constrained baseline expected, got {cs}"
        dec = av.CodecContext.create("h264", "r")  # each chunk decodes on its own
        got = [f.to_ndarray(format="rgb24") for p, _ in pk for f in dec.decode(av.Packet(p))]
        got += [f.to_ndarray(format="rgb24") for f in dec.decode(None)]
        assert len(got) == 8 and got[0].shape == (size, size, 3)
        psnr = 10 * np.log10(255 ** 2 / np.mean((np.stack(got).astype(float) - frames) ** 2))
        kb = sum(len(p) for p, _ in pk) / 1024
        print(f"{size}px {kbps} kbit/s target: {kb:.1f} KB/chunk = {kb * 8 * 1.024 * 2:.0f} kbit/s, "
              f"PSNR {psnr:.1f} dB, encode {ms:.1f} ms, {cs}")
        assert psnr > 30, "decoded frames should match the input"
    print("ok")
