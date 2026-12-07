"""AvatarForcing vs AURA-1.3B on one L40S: speed, latency and quality side by side, from result files only.

Inputs (all in results/):
  AvatarForcing: avatarforcing_speed_<res>.json, avatarforcing_<qtag>.json (bench/avatarforcing_bench.py),
                 syncnet_avatarforcing_<qtag>.json (bench/syncnet_eval.py on the clips on the kao-work Volume)
  AURA: aura_l40s_eager_asreleased.json, aura_l40s_sg_b1_sage.json, aura_l40s_sg_b2_steps2.json,
        engine_l40s_serial_s2_paced.json, engine_l40sx2_2gpu_s4_paced.json, syncnet_qset_ref.json,
        syncnet_qset_steps2.json, avatarforcing_aura_metrics.json (same mp4 metrics on AURA's quality-set clips)
Output: results/avatarforcing_compare.json. Runs on the Mac (numbers only, no models).

Usage: .venv/bin/python scripts/avatarforcing_compare.py
"""

import json
import os

import numpy as np

R = "results"
AURA_FPS = 16


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def af_floor_delay(fs):
    """Audio-to-frame delay with zero compute for the block of latent frames [fs, fs+4) (fs >= 1): its window ends at
    latent fs+16, whose audio ends at 4(fs+15)/25 s (utils/inject.py:3-7); video frames 4fs-3 .. 4fs+12 play audio
    [v/25, (v+1)/25). Returns per-frame delays in s."""
    need = 4 * (fs + 15) / 25
    return [need - (v + 1) / 25 for v in range(4 * fs - 3, 4 * fs + 13)]


def aura_frame_delays(engine):
    """Per-frame audio-to-frame delay from AURA's paced engine run: frame g (global, 16 fps) plays audio
    [g/16, (g+1)/16); it is ready when its chunk is (ready_s)."""
    out, g = [], 0
    for c in engine["chunks"]:
        for _ in range(c["frames"]):
            out.append(c["ready_s"] - (g + 1) / AURA_FPS)
            g += 1
    return out


def pstats(xs):
    xs = np.asarray(xs, float)
    return {"n": int(len(xs)), "p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)),
            "max": float(xs.max()), "min": float(xs.min()), "mean": float(xs.mean())}


def speed_section():
    rows = {}
    for res in ("576", "832x480"):
        path = f"avatarforcing_speed_{res}.json"
        if not os.path.exists(os.path.join(R, path)):
            continue
        d = load(path)
        for run, r in d["runs"].items():
            s = r["summary"]
            rows[f"avatarforcing_{res}_{run}"] = {
                "file": path, "resolution": d["resolution"], "fps": 25, "steps": "1 pass over a 4-block window",
                "step_ms_p50": s["step_wall_ms_full_windows"]["p50"], "step_ms_p99": s["step_wall_ms_full_windows"]["p99"],
                "step_ms_max": s["step_wall_ms_full_windows"]["max"],
                "dit_ms_p50": s["dit_window_ms_full_windows"]["p50"] + s["dit_cache_update_ms_full_windows"]["p50"],
                "vae_ms_p50": s["vae_ms_per_block"]["p50"], "audio_feat_ms_p50": s["audio_feat_ms_full_windows"]["p50"],
                "video_s_per_step": s["seconds_of_video_per_block"],
                "compute_s_per_video_s": s["step_wall_ms_full_windows"]["p50"] / 1000 / s["seconds_of_video_per_block"],
                "ms_per_video_frame_p50": s["ms_per_video_frame_p50"],
                "late_frames_by_buffer": s["schedule"]["late_frames_by_buffer"],
                "min_startup_buffer_s": s["schedule"]["min_startup_buffer_s_for_zero_late"],
                "per_frame_audio_to_frame_s": s["per_frame_audio_to_frame_s"],
                "window_audio_complete_to_frames_s": s["window_audio_complete_to_frames_s"],
                "peak_memory_gib": s["peak_memory_gib"],
                "streaming_vs_offline_audio_features": s.get("streaming_vs_offline_audio_features"),
            }
    for name, path, note in (
            ("aura_as_released_eager_4steps", "aura_l40s_eager_asreleased.json", "as released"),
            ("aura_compile_vae_sage_4steps", "aura_l40s_sg_b1_sage.json", "kao ladder, output within seed noise"),
            ("aura_compile_vae_sage_2steps", "aura_l40s_sg_b2_steps2.json", "kao ladder + 2 steps")):
        d = load(path)
        s = d["summary"]
        rows[name] = {"file": path, "resolution": d["resolution"], "fps": d.get("fps", 16), "note": note,
                      "chunk_ms_p50": s["chunk_wall_ms_steady"]["p50"], "chunk_ms_max": s["chunk_wall_ms_steady"]["max"],
                      "video_s_per_step": s["chunk_seconds_of_video"],
                      "compute_s_per_video_s": s["chunk_wall_ms_steady"]["p50"] / 1000 / s["chunk_seconds_of_video"],
                      "ms_per_video_frame_p50": s["chunk_wall_ms_steady"]["p50"] / (s["chunk_seconds_of_video"] * 16),
                      "peak_memory_gib": d.get("peak_memory_gib")}
    for name, path in (("aura_paced_1xL40S_2steps", "engine_l40s_serial_s2_paced.json"),
                       ("aura_paced_2xL40S_4steps", "engine_l40sx2_2gpu_s4_paced.json")):
        d = load(path)
        rows[name] = {"file": path, "chunk_audio_complete_to_frames_s": d["summary"]["audio_to_frames_s_steady"],
                      "per_frame_audio_to_frame_s_derived": pstats(aura_frame_delays(d)[16:]),
                      "late_frames_by_buffer": d["schedule"]["late_frames_by_buffer"]}
    floor = af_floor_delay(5)
    aura_floor = [1.0 - (i + 1) / 16 for i in range(16)]
    return {"rows": rows, "algorithmic_floor_s": {
        "avatarforcing_per_frame": pstats(floor),
        "avatarforcing_note": "zero compute; a block waits for its window's audio: 12 latents (48 video frames, 1.92 s) "
                              "past the block's end",
        "aura_per_frame": pstats(aura_floor),
        "aura_note": "zero compute; a frame waits for the end of its 1 s chunk"}}


def best_track(c):
    tr = c.get("tracks") or []
    return max(tr, key=lambda t: t["frames"]) if tr else None


def sync_rows(path):
    if not os.path.exists(os.path.join(R, path)):
        return {}
    out = {}
    for c in load(path)["clips"]:
        t = best_track(c)
        if t:
            out[c["name"]] = {"lse_c": t["lse_c"], "lse_d": t["lse_d"], "offset": t["av_offset_frames"]}
    return out


def quality_section(qtags):
    am = load("avatarforcing_aura_metrics.json") if os.path.exists(os.path.join(R, "avatarforcing_aura_metrics.json")) else None
    systems = {}
    for cfg in ("ref", "steps2"):
        sync = sync_rows(f"syncnet_qset_{cfg}.json")
        mp4 = {r["clip"]: r for r in am["configs"].get(cfg, [])} if am else {}
        systems[f"aura_{cfg}"] = {k: {**v, "sharpness": mp4.get(k, {}).get("sharpness_mp4"),
                                      "seam_ratio": mp4.get(k, {}).get("temporal_mp4", {}).get("seam_ratio"),
                                      "adjacent_diff": mp4.get(k, {}).get("temporal_mp4", {}).get("mean_adjacent_diff")}
                                  for k, v in sync.items()}
    for qt in qtags:
        if not os.path.exists(os.path.join(R, f"avatarforcing_{qt}.json")):
            continue
        q = {c["clip"]: c for c in load(f"avatarforcing_{qt}.json")["clips"]}
        sync = sync_rows(f"syncnet_avatarforcing_{qt}.json")
        systems[f"avatarforcing_{qt}"] = {
            k: {**sync.get(k, {"lse_c": None, "lse_d": None, "offset": None}),
                "sharpness": c["sharpness_mp4_excl_frame0"], "seam_ratio": c["temporal_mp4"]["seam_ratio"],
                "adjacent_diff": c["temporal_mp4"]["mean_adjacent_diff"]} for k, c in q.items()}
    out = {"systems": {}, "paired_vs_aura_ref": {}, "seed_floor": {}}
    ref = systems.get("aura_ref", {})
    for name, rows in systems.items():
        summ = {"n": len(rows)}
        for m in ("lse_c", "lse_d", "offset", "sharpness", "seam_ratio", "adjacent_diff"):
            vals = [r[m] for r in rows.values() if r.get(m) is not None]
            summ[m] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                       "n": len(vals)} if vals else None
        out["systems"][name] = summ
        floor = {}
        for m in ("lse_c", "lse_d", "sharpness"):
            diffs = []
            for k, r in rows.items():
                if k.endswith("_s42"):
                    o = rows.get(k[:-4] + "_s1042")
                    if o and r.get(m) is not None and o.get(m) is not None:
                        diffs.append(abs(r[m] - o[m]))
            floor[m] = float(np.mean(diffs)) if diffs else None
        out["seed_floor"][name] = floor
        if name != "aura_ref":
            pd = {}
            for m in ("lse_c", "lse_d", "sharpness", "seam_ratio"):
                ks = [k for k in rows if rows[k].get(m) is not None and ref.get(k, {}).get(m) is not None]
                d = [rows[k][m] - ref[k][m] for k in ks]
                pd[m] = {"n": len(d), "mean_delta": float(np.mean(d)), "ci95": boot_ci(d)} if len(d) > 1 else None
            out["paired_vs_aura_ref"][name] = pd
    out["per_clip"] = systems
    out["note"] = ("Pairs share face, voice and seed number only (different models, different noise). AURA clips are "
                   "16 fps, resampled to 25 fps by syncnet_python; AvatarForcing clips are native 25 fps. Sharpness is "
                   "the centre-crop Laplacian-variance proxy on decoded mp4 frames.")
    return out


def main():
    out = {"speed": speed_section(), "quality": quality_section(["q576", "q576_stream", "q832x480"])}
    with open(os.path.join(R, "avatarforcing_compare.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/avatarforcing_compare.json")
    return out


if __name__ == "__main__":
    fl = af_floor_delay(5)
    assert len(fl) == 16 and abs(min(fl) - 1.88) < 1e-9 and abs(max(fl) - 2.48) < 1e-9, (min(fl), max(fl))
    assert boot_ci([1.0, 1.0, 1.0]) == [1.0, 1.0]
    out = main()
    sp = out["speed"]["rows"]
    assert "aura_as_released_eager_4steps" in sp and sp["aura_compile_vae_sage_4steps"]["compute_s_per_video_s"] > 1.0
    for k, v in sp.items():
        if k.startswith("avatarforcing_"):
            assert v["video_s_per_step"] == 0.64 and v["compute_s_per_video_s"] > 0
    print("self-check passed")
