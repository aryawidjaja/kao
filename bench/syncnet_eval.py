"""SyncNet lip-sync scores (LSE-C, LSE-D, AV offset) for talking-head mp4 clips, the standard syncnet_python way.

Runs inside the kao-metrics Modal image (bench/modal_metrics.py), where joonson/syncnet_python (MIT) is cloned at a
pinned commit in $KAO_SYNCNET_DIR with its pretrained weights. For each clip it runs, unmodified:
  1. run_pipeline.py: ffmpeg converts the input to 25 fps (`-qscale:v 2 -async 1 -r 25`, run_pipeline.py:267) and
     extracts 16 kHz mono PCM audio (`-ac 1 -vn -acodec pcm_s16le -ar 16000`, :279); S3FD face detection at 0.25 scale,
     PySceneDetect shot split, IoU tracking, 224x224 face crops.
  2. run_syncnet.py: per face track, SyncNet distance between 5-frame lip windows and audio MFCC windows for shifts of
     -vshift..+vshift frames (vshift 15, the script default). LSE-D = min over shifts of the frame-averaged distance,
     LSE-C = median - min of that curve, AV offset = vshift - argmin (SyncNetInstance.py:138-144).
kao's AURA clips are 16 fps, so step 1 resamples them to 25 fps by repeating frames (25/16 = 1.5625 output frames per
source frame). That is what syncnet_python does to any non-25 fps input; it is recorded in every result file.

Sanity floor: the repo's own data/example.avi (real talking head, from download_model.sh), the same with its audio
delayed and advanced by 0.5 s, and the same re-encoded to kao's format (16 fps H.264, 24 kHz mono AAC) to measure what
the 16 -> 25 fps resampling alone costs.

Usage (inside the container, from the kao root):
  python bench/syncnet_eval.py --tag l4_first --clips media/generated/a.mp4 media/generated/b.mp4
"""

import argparse
import glob
import importlib.metadata as md
import json
import os
import pickle
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SN = os.environ.get("KAO_SYNCNET_DIR", "/opt/syncnet_python")
WORK = "/tmp/syncnet_work"
INPUTS = "/tmp/syncnet_inputs"
DEFAULT_MIN_TRACK = 100  # run_pipeline.py:30 (frames at 25 fps = 4.0 s); a track must be LONGER than this (:90)

# Copied verbatim from the pinned syncnet_python source for the record (the scripts themselves run them).
PIPELINE_CONVERSION = {
    "video_to_25fps (run_pipeline.py:267)":
        "ffmpeg -y -loglevel error -i <input> -qscale:v 2 -async 1 -r 25 <data_dir>/pyavi/<ref>/video.avi",
    "frames (run_pipeline.py:272)":
        "ffmpeg -y -loglevel error -i <pyavi>/video.avi -qscale:v 2 -threads 1 -f image2 <pyframes>/%06d.jpg",
    "audio_16k_mono (run_pipeline.py:278)":
        "ffmpeg -y -loglevel error -i <pyavi>/video.avi -ac 1 -vn -acodec pcm_s16le -ar 16000 <pyavi>/audio.wav",
    "crop_audio (run_pipeline.py:159)":
        "ffmpeg -y -loglevel error -i <pyavi>/audio.wav -ss <start> -to <end> <pytmp>/audio.wav",
    "crop_mux (run_pipeline.py:170)":
        "ffmpeg -y -loglevel error -i <crop>t.avi -i <pytmp>/audio.wav -c:v copy -c:a copy <crop>.avi",
    "syncnet_frames (SyncNetInstance.py:60)":
        "ffmpeg -y -loglevel error -i <crop>.avi -threads 1 -f image2 <tmp>/%06d.jpg",
    "syncnet_audio (SyncNetInstance.py:65)":
        "ffmpeg -y -loglevel error -i <crop>.avi -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 <tmp>/audio.wav",
}


def sh(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def probe(path):
    rc, out = sh(["ffprobe", "-v", "error", "-show_entries",
                  "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration,nb_frames",
                  "-of", "json", str(path)])
    return json.loads(out)["streams"] if rc == 0 else {"error": out[-500:]}


def make_reference_inputs():
    """Real-video floor inputs built from syncnet_python's data/example.avi. Returns [(name, path, ffmpeg cmd)]."""
    os.makedirs(INPUTS, exist_ok=True)
    src = f"{SN}/data/example.avi"
    jobs = [
        ("ref_example", None),
        ("ref_example_audio_delay_0.5s",  # audio plays 0.5 s later than the lips
         ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", "adelay=500:all=1", "-c:v", "copy",
          "-c:a", "pcm_s16le", "-shortest", f"{INPUTS}/ref_example_audio_delay_0.5s.avi"]),
        ("ref_example_audio_advance_0.5s",  # audio plays 0.5 s earlier than the lips
         ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", "atrim=start=0.5,asetpts=PTS-STARTPTS", "-c:v",
          "copy", "-c:a", "pcm_s16le", f"{INPUTS}/ref_example_audio_advance_0.5s.avi"]),
        ("ref_example_as_kao_16fps",  # same real video in kao's clip format: 16 fps H.264 + 24 kHz mono AAC
         ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-r", "16", "-c:v", "libx264", "-crf", "18", "-pix_fmt",
          "yuv420p", "-c:a", "aac", "-ar", "24000", "-ac", "1", f"{INPUTS}/ref_example_as_kao_16fps.mp4"]),
    ]
    out = []
    for name, cmd in jobs:
        if cmd is None:
            out.append((name, src, None))
            continue
        rc, log = sh(cmd)
        assert rc == 0, f"ffmpeg failed for {name}: {log[-800:]}"
        out.append((name, cmd[-1], " ".join(cmd)))
    return out


def parse_syncnet_log(log):
    offs = [int(x) for x in re.findall(r"AV offset:\s+(-?\d+)", log)]
    dists = [float(x) for x in re.findall(r"Min dist:\s+([-\d.]+)", log)]
    confs = [float(x) for x in re.findall(r"Confidence:\s+([-\d.]+)", log)]
    assert len(offs) == len(dists) == len(confs), "unparseable run_syncnet.py log"
    return list(zip(offs, dists, confs))


def score_clip(name, path, vshift, fallback_min_track):
    rec = {"name": name, "input": str(path), "input_probe": probe(path)}
    min_track = DEFAULT_MIN_TRACK
    for attempt in (DEFAULT_MIN_TRACK, fallback_min_track):
        min_track = attempt
        cmd = [sys.executable, "run_pipeline.py", "--videofile", str(Path(path).resolve()), "--reference", name,
               "--data_dir", WORK, "--overwrite", "--min_track", str(min_track)]
        rc, log = sh(cmd, cwd=SN)
        rec["pipeline_cmd"] = " ".join(cmd[1:])
        if rc != 0:
            rec["error"] = f"run_pipeline.py exit {rc}: {log[-1500:]}"
            return rec
        crops = sorted(glob.glob(f"{WORK}/pycrop/{name}/0*.avi"))
        if crops:
            break
        print(f"[{name}] no face track with min_track={min_track}", flush=True)
    rec["min_track"] = min_track
    rec["min_track_is_default"] = min_track == DEFAULT_MIN_TRACK
    rec["converted_25fps_probe"] = probe(f"{WORK}/pyavi/{name}/video.avi")
    rec["frames_25fps"] = len(glob.glob(f"{WORK}/pyframes/{name}/*.jpg"))
    if not crops:
        rec["error"] = f"no face track longer than {min_track} frames (also tried {DEFAULT_MIN_TRACK})"
        return rec
    with open(f"{WORK}/pywork/{name}/tracks.pckl", "rb") as f:
        tracks = pickle.load(f)
    cmd = [sys.executable, "run_syncnet.py", "--videofile", str(Path(path).resolve()), "--reference", name,
           "--data_dir", WORK, "--vshift", str(vshift)]
    rc, log = sh(cmd, cwd=SN)
    rec["syncnet_cmd"] = " ".join(cmd[1:])
    if rc != 0:
        rec["error"] = f"run_syncnet.py exit {rc}: {log[-1500:]}"
        return rec
    parsed = parse_syncnet_log(log)
    with open(f"{WORK}/pywork/{name}/activesd.pckl", "rb") as f:
        all_dists = pickle.load(f)  # per track: (frames, 2*vshift+1) distances
    assert len(parsed) == len(all_dists) == len(crops) == len(tracks)
    rec["tracks"] = []
    for i, ((off, dmin, conf), d, tr) in enumerate(zip(parsed, all_dists, tracks)):
        mdist = np.asarray(d).mean(0)  # same reduction as SyncNetInstance.py:139-144
        re_off, re_min, re_conf = vshift - int(mdist.argmin()), float(mdist.min()), float(np.median(mdist) - mdist.min())
        # median of an odd-length (2*vshift+1) curve is exact, so the log (3 decimals) must match the recompute
        assert re_off == off and abs(re_min - dmin) < 2e-3 and abs(re_conf - conf) < 2e-3, (off, dmin, conf, re_off)
        rec["tracks"].append({
            "track": i, "av_offset_frames": off, "av_offset_s": off / 25.0, "lse_d": dmin, "lse_c": conf,
            "offset_at_search_edge": abs(off) == vshift,
            "frames": int(len(tr["track"]["frame"])), "first_frame": int(tr["track"]["frame"][0]),
            "syncnet_windows": int(np.asarray(d).shape[0]),
            "mean_face_box_half_size_px": float(np.mean(tr["proc_track"]["s"])),
            "dist_curve_by_offset": {str(vshift - k): round(float(v), 4) for k, v in enumerate(mdist)},
        })
    rec["n_tracks"] = len(rec["tracks"])
    return rec


def metadata(cmdline):
    import torch

    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    ffv = sh(["ffmpeg", "-version"])[1].splitlines()[0]
    sn_head = sh(["git", "-C", SN, "rev-parse", "HEAD"])[1].strip()
    wsize = {p: os.path.getsize(f"{SN}/{p}") for p in
             ("data/syncnet_v2.model", "data/example.avi", "detectors/s3fd/weights/sfd_face.pth")}
    return {
        "machine": os.environ.get("KAO_MACHINE", "unknown"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "nvidia_smi": smi, "torch": torch.__version__, "cuda": torch.version.cuda,
        "packages": {p: ver(p) for p in ["scenedetect", "opencv-python-headless", "python_speech_features", "scipy",
                                         "numpy", "torchvision"]},
        "ffmpeg": ffv, "python": sys.version.split()[0],
        "syncnet_python_repo": "https://github.com/joonson/syncnet_python (MIT)",
        "syncnet_python_commit": sn_head, "syncnet_python_commit_expected": os.environ.get("KAO_SYNCNET_COMMIT"),
        "weights_bytes": wsize,
        "weights_source": "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/ (URLs in download_model.sh)",
        "kao_git": os.environ.get("KAO_GIT", "unknown"), "command": cmdline,
        "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "seed": None, "seed_note": "no sampling: detection, tracking and SyncNet are deterministic given the input",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--vshift", type=int, default=15)  # run_syncnet.py default
    ap.add_argument("--fallback_min_track", type=int, default=50)
    ap.add_argument("--no_reference", action="store_true")
    args = ap.parse_args()
    cmdline = " ".join(["python"] + sys.argv)

    items = [] if args.no_reference else make_reference_inputs()
    ref_cmds = {n: c for n, _, c in items}
    items += [(Path(c).stem, c, None) for c in args.clips]
    clips = []
    for name, path, _ in items:
        print(f"=== {name}: {path}", flush=True)
        rec = score_clip(name, path, args.vshift, args.fallback_min_track)
        if ref_cmds.get(name):
            rec["made_with"] = ref_cmds[name]
        print(json.dumps({k: rec.get(k) for k in ("name", "min_track", "frames_25fps", "error")}), flush=True)
        for t in rec.get("tracks", []):
            print(f"  track {t['track']}: offset {t['av_offset_frames']:+d} LSE-D {t['lse_d']:.3f} "
                  f"LSE-C {t['lse_c']:.3f} ({t['frames']} frames)", flush=True)
        clips.append(rec)

    out = {
        "what": "SyncNet LSE-C / LSE-D / AV offset via joonson/syncnet_python run_pipeline.py + run_syncnet.py",
        "metadata": metadata(cmdline),
        "conversion": {
            "summary": ("Every input is converted by run_pipeline.py to 25 fps video and 16 kHz mono PCM audio. kao's "
                        "AURA clips are 16 fps (576x576, 24 kHz mono AAC), so their video is RESAMPLED 16 -> 25 fps "
                        "by ffmpeg frame repetition (-r 25), and the 24 kHz audio is resampled to 16 kHz."),
            "commands": PIPELINE_CONVERSION,
            "reference_input_commands": {n: c for n, c in ref_cmds.items() if c},
        },
        "settings": {"vshift": args.vshift, "default_min_track": DEFAULT_MIN_TRACK,
                     "fallback_min_track": args.fallback_min_track, "facedet_scale": 0.25, "min_face_size": 100,
                     "batch_size": 20},
        "definitions": {"lse_d": "min over offsets of frame-mean SyncNet distance (lower is better)",
                        "lse_c": "median minus min of that curve (higher is better)",
                        "av_offset_frames": "vshift - argmin, in 25 fps frames (0.04 s each)"},
        "clips": clips,
    }
    os.makedirs("results", exist_ok=True)
    path = f"results/syncnet_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path, flush=True)
    return out


if __name__ == "__main__":
    out = main()
    by = {c["name"]: c for c in out["clips"]}
    assert out["metadata"]["syncnet_python_commit"] == out["metadata"]["syncnet_python_commit_expected"]
    for c in out["clips"]:
        assert "error" in c or c["tracks"], c["name"]
    if "ref_example" in by:
        ref = by["ref_example"]["tracks"][0]
        assert abs(ref["av_offset_frames"]) <= 5 and ref["lse_c"] > 5, ref  # README: offset 3, conf ~10.0
        for s in ("ref_example_audio_delay_0.5s", "ref_example_audio_advance_0.5s"):
            t = by[s]["tracks"][0]
            # 0.5 s = 12.5 frames: the found offset must move by >= 10 frames (or hit the +-vshift edge)
            assert abs(t["av_offset_frames"] - ref["av_offset_frames"]) >= 10 or t["offset_at_search_edge"], (s, t)
    errors = [c["name"] for c in out["clips"] if "error" in c]
    print("self-check passed; clips with errors:", errors)
