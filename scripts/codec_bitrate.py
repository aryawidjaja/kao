"""How many bits does the face video need? Compares what the app sends today (one JPEG per frame, quality 65,
384 x 384, 16 fps, results/app_smoke_*: ~14-15 KB per frame) with real-time video codecs (H.264 x264 zerolatency,
VP8 realtime) at the same image quality (SSIM against the same 384 px frames). Each codec gets a keyframe every
8 frames (one per 0.5 s face chunk), so a dropped chunk never breaks the next one.

Input: an AURA output video already in media/generated (it was H.264 encoded once, so it is slightly smoother than
raw AURA frames; JPEG and the codecs see the same frames, so the comparison is fair, but absolute sizes are
optimistic for all of them). CPU only, runs in about a minute on the Mac with nice.

    nice -n 10 .venv/bin/python scripts/codec_bitrate.py --out results/codec_bitrate_384.json
"""
import argparse
import io
import json
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FPS, SIZE, GOP = 16, 384, 8


def frames(src):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={SIZE}:{SIZE}:flags=area", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)


def ssim_of(ref_rgb, test_path):
    """SSIM (ffmpeg ssim filter) with both sides decoded to RGB first: JPEG decodes to full-range YUV and the codecs to
    limited range, and the ssim filter does not convert ranges, so comparing YUV directly would be biased."""
    test_rgb = Path(str(ref_rgb) + ".test.rgb")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", test_path, "-f", "rawvideo", "-pix_fmt", "rgb24", str(test_rgb)], check=True)
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS)]
    log = subprocess.run(["ffmpeg", "-v", "info", *raw, "-i", str(test_rgb), *raw, "-i", str(ref_rgb), "-lavfi",
                          "[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]ssim", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    test_rgb.unlink()
    return float(re.findall(r"All:([0-9.]+)", log)[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="media/generated/live_duplex_l40sx3_s4_c05.mp4")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    fr = frames(str(ROOT / a.src))
    n, secs = len(fr), len(fr) / FPS
    tmp = Path(tempfile.mkdtemp(prefix="kao-codec-", dir=os.environ.get("TMPDIR")))
    ref_rgb = tmp / "ref.rgb"  # the exact frames every format is scored against
    ref_rgb.write_bytes(fr.tobytes())
    ref = tmp / "ref.y4m"  # lossless encoder input
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS),
                    "-i", "-", "-pix_fmt", "yuv444p", str(ref)], input=fr.tobytes(), check=True)
    res = {}
    for q in (40, 55, 65):  # the app's VIDEO_LEVELS qualities (app/server.py)
        d = tmp / f"jpeg{q}"; d.mkdir()
        sizes = []
        for i, f in enumerate(fr):
            b = io.BytesIO(); Image.fromarray(f).save(b, "JPEG", quality=q); sizes.append(b.tell())
            (d / f"{i:05d}.jpg").write_bytes(b.getvalue())
        s = ssim_of(ref_rgb, str(d / "%05d.jpg"))
        res[f"jpeg_q{q}"] = {"kbit_s": round(8 * sum(sizes) / secs / 1000, 1), "kb_per_frame": round(sum(sizes) / n / 1000, 2), "ssim": s}
    enc = {"h264_x264_zerolatency": lambda r: ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-b:v", f"{r}k",
                                               "-maxrate", f"{r}k", "-bufsize", f"{r // 2}k", "-g", str(GOP), "-keyint_min", str(GOP),
                                               "-bf", "0", "-pix_fmt", "yuv420p"],
           "vp8_realtime": lambda r: ["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-b:v", f"{r}k",
                                      "-maxrate", f"{r}k", "-bufsize", f"{r // 2}k", "-g", str(GOP), "-keyint_min", str(GOP),
                                      "-pix_fmt", "yuv420p"]}
    for name, args in enc.items():
        res[name] = []
        for rate in (150, 250, 400, 600, 900):
            out = tmp / f"{name}_{rate}.{'mp4' if 'h264' in name else 'webm'}"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ref), *args(rate), "-an", str(out)], check=True)
            kbit = 8 * out.stat().st_size / secs / 1000
            res[name].append({"target_kbit_s": rate, "kbit_s": round(kbit, 1), "ssim": ssim_of(ref_rgb, str(out))})
    j65 = res["jpeg_q65"]
    match = {}
    for name in enc:
        ok = [r for r in res[name] if r["ssim"] >= j65["ssim"]]
        match[name] = ({"kbit_s": ok[0]["kbit_s"], "ssim": ok[0]["ssim"], "times_smaller_than_jpeg_q65": round(j65["kbit_s"] / ok[0]["kbit_s"], 1)}
                       if ok else None)
    ffv = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    git = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    r = {"results": res, "codec_at_jpeg_q65_ssim": match,
         "setup": {"source": a.src, "frames": n, "seconds": secs, "resolution": f"{SIZE}x{SIZE}", "fps": FPS,
                   "keyframe_every_frames": GOP, "ssim_reference": "same 384 px frames as RGB; every candidate decoded to RGB; SSIM on planar RGB (ffmpeg ssim)",
                   "jpeg": "Pillow (libjpeg), quality = app/server.py VIDEO_LEVELS qualities; the app uses nvjpeg on the GPU",
                   "caveat": "source was H.264 encoded once already; sizes for all formats are a lower bound"},
         "metadata": {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                      "machine": f"Mac ({platform.machine()}), CPU only, no model", "ffmpeg": ffv, "pillow": Image.__version__,
                      "numpy": np.__version__, "kao_git": git, "command": "nice -n 10 .venv/bin/python scripts/codec_bitrate.py "
                      + (f"--out {a.out}" if a.out else "")}}
    print(json.dumps(r, indent=1))
    if a.out:
        Path(ROOT / a.out).write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    r = main()
    j = r["results"]["jpeg_q65"]
    assert 5 < j["kb_per_frame"] < 40, "JPEG q65 size should be near the app's measured 14-15 KB per frame"
    assert all(0.5 < x["ssim"] <= 1 for k in ("h264_x264_zerolatency", "vp8_realtime") for x in r["results"][k])
    print("ok")
