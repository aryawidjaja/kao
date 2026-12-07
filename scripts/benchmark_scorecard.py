"""Put kao's existing measurements next to the published numbers they can (or cannot) be compared with.

CPU only, no model, no network: it reads kao result files and a hand-copied table of published numbers. Every published
number carries the place it was read (arXiv id + table, repo file, or page) on 2026-12-05; the copies of those sources
are in .cache/research_tmp/bench/ (gitignored). Write-up: docs/research/benchmarks.md.

What it computes (nothing new is measured):
  1. Face lip sync (SyncNet LSE-C / LSE-D, syncnet_python @907c0b5) for the released AURA-1.3B config and kao's served
     configs on kao's 12-clip quality set (3 faces x 2 voices x 2 seeds), per clip from the syncnet_qset_*.json files,
     with a bootstrap 95% CI over clips; and the SyncNet floor on syncnet_python's own real example clip.
  2. kao's voice hold (how long Moshi's voice is held back so the face is in sync): server-side D from the live
     2 x L40S run and from three calm-network one-H100 Chrome calls, and the delay the page actually held at the end of
     each call.
  3. A DERIVED, not measured, "reply onset as heard" = published Moshi Full-Duplex-Bench v1 smooth-turn latency (two
     harnesses that disagree) + kao's server-side hold. Network one-way time is not included. Label it as a sum of
     numbers from different experiments wherever it is used.

    python3 scripts/benchmark_scorecard.py --out results/benchmark_scorecard_inputs.json
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SYNCNET_SETS = {
    # name: (file, what it is)
    "released_aura_1s_chunks_4steps": ("results/syncnet_qset_ref.json",
                                       "AURA-1.3B as released (eager, 4 steps, 1 s chunks), L40S"),
    "kao_served_0p5s_chunks_4steps": ("results/syncnet_qset_fpb2w2_s4.json",
                                      "kao served config (compile, 0.5 s chunks fpb2w2, 4 steps), L40S"),
    "kao_served_0p5s_chunks_2steps": ("results/syncnet_qset_fpb2w2_s2.json",
                                      "kao served config (compile, 0.5 s chunks fpb2w2, 2 steps = app default), L40S"),
}
SYNCNET_FLOOR = "results/syncnet_l4_first.json"

LIVE_DUPLEX = "results/live_duplex_l40sx2_face0_s2.json"
# Calm-network one-H100 2-step app calls (LOG 2026-12-02 01:19 and 2026-12-04 19:03). Excluded: 2026-12-04 20:16
# (50-65 % packet loss) and 20:39 (server hot-reloaded during the run), both marked invalid in docs/LOG.md.
CHROME_CALLS = ["results/chrome_s2_20261202_0119_chrome_ws1.json", "results/chrome_s2_20261202_0119_chrome_ws2.json",
                "results/chrome_s2_20261204_1903_chrome_ws1.json"]
IDLE_FACE = ["results/idle_face_l40s_s1.json", "results/idle_face_l40s_s2.json"]

# Published numbers, copied by hand from the primary source (location given). Units as in the source.
PUBLISHED = {
    "aura_paper_table1_hallo3_test": {
        "source": "arXiv 2611.26540v1 (AURA), Table 1 'Main results on Hallo3 test' (100 clips, 10 s, internal audio)",
        "columns": ["params", "res", "steps", "total_fps_H100", "FID", "FVD", "JEDi", "CSIM", "SyncC", "SyncD", "WE"],
        "rows": {
            "Hallo3": ["14.5B", "480p", 50, 0.22, 42.8, 183.4, 0.180, 0.74, 5.06, 9.9, 0.0036],
            "Wan-S2V": ["14B", "720p", 40, 0.08, 57.7, 196.4, 0.257, 0.71, 5.42, 9.0, 0.0032],
            "TalkVerse": ["5B", "720p", 50, 0.58, 58.5, 210.8, 0.398, 0.74, 3.82, 10.5, 0.0019],
            "Live Avatar": ["14B", "480p", 4, 1.9, 52.0, 181.1, 0.442, 0.77, 4.90, 9.3, 0.0039],
            "AURA 5B": ["5B", "720p", 4, 9.7, 56.9, 195.5, 0.313, 0.79, 4.30, 9.87, 0.0032],
            "AURA 1.3B": ["1.3B", "480p", 4, 20.7, 56.8, 177.1, 0.403, 0.84, 4.07, 9.93, 0.0036],
        },
    },
    "aura_paper_table2_celebvhq_test": {
        "source": "arXiv 2611.26540v1 (AURA), Table 2 'Main results on CelebV-HQ test' (150 clips, 8-20 s TTS audio)",
        "columns": ["FID", "FVD", "JEDi", "CSIM", "SyncC", "SyncD", "WE"],
        "rows": {
            "Hallo3": [39.1, 202.5, 0.243, 0.71, 6.23, 9.4, 0.0038],
            "Wan-S2V": [50.4, 289.6, 0.577, 0.62, 6.24, 8.9, 0.0061],
            "TalkVerse": [53.2, 255.9, 0.582, 0.59, 4.78, 10.5, 0.0059],
            "Live Avatar": [52.4, 267.5, 1.010, 0.67, 5.90, 9.2, 0.0057],
            "AURA 5B": [54.0, 208.1, 0.320, 0.72, 4.94, 10.0, 0.0043],
            "AURA 1.3B": [51.5, 248.8, 0.574, 0.77, 4.76, 10.1, 0.0046],
        },
    },
    "hallo3_syncc_across_papers": {
        "note": "The same model (Hallo3) scored by five papers on five test sets: Sync-C is not portable across papers.",
        "rows": {
            "AURA Table 1 (Hallo3 test)": 5.06,
            "Hallo3 paper Table 1 (HDTF; real video 7.372)": 6.527,
            "LiveTalk Table 1 (HDTF; ground truth 8.06)": 6.01,
            "Avatar Forcing Table 2 (HDTF, 50 videos)": 7.487,
            "DyStream Table 1 (HDTF-100; ground truth 7.614)": 6.814,
            "Kling AvatarForcing Table 1 (CelebV-HQ)": 2.67,
            "Live Avatar Table 2 (GenBench-ShortVideo)": 4.74,
        },
        "sources": ["arXiv 2611.26540v1 T1", "arXiv 2412.00733v4 T1", "arXiv 2512.23576v1 T1", "arXiv 2601.00664v2 T2",
                    "arXiv 2512.24408v2 T1", "arXiv 2603.14331v2 T1", "arXiv 2512.04677 T2"],
    },
    "fdb_v1_moshi": {
        "note": "Full-Duplex-Bench v1, Moshi. Two harnesses, very different numbers. Latency in s, from end of user "
                "speech to model response start, mean over samples.",
        "columns": ["pause_TOR_syn", "pause_TOR_candor", "bc_TOR", "bc_freq", "bc_JSD", "turn_TOR", "turn_latency_s",
                    "int_TOR", "int_gpt4o", "int_latency_s"],
        "rows": {
            "Moshi (Lin et al., arXiv 2503.04721v3 Table III; repo README)":
                [0.985, 0.980, 1.000, 0.001, 0.957, 0.941, 0.265, 1.000, 0.765, 0.257],
            "Moshi (Kyutai, arXiv 2606.11167 Table 1; 3 s silence prepended, BC script resample bug fixed)":
                [0.445, 0.528, 0.255, 0.074, 0.824, 0.739, 0.162, 0.920, 3.440, 1.377],
            "PersonaPlex (arXiv 2602.06053v1 Table 2)":
                [0.584, 0.662, 0.327, 0.025, 0.649, 0.992, 0.070, 1.000, 4.210, 0.400],
            "GPT-Realtime (FDB repo v1_v1.5/README.md)":
                [0.010, 0.120, 0.000, 0.007, 0.980, 1.000, 1.470, 0.970, 3.850, 1.500],
            "Gemini 3.1 Flash Live minimal (FDB repo v1_v1.5/README.md)":
                [0.022, 0.153, 0.727, 0.044, 0.807, 1.000, 0.567, 1.000, 3.575, 0.337],
        },
    },
    "fd_bench_moshiko": {
        "source": "arXiv 2507.19040v1 (FD-Bench) Table 4, CosyVoice2 input, Easy/Medium/Hard interruption; "
                  "moshiko-pytorch-bf16 commit 2bfc9ae6 (same weights kao loads). Medians in ms.",
        "columns": ["SRR_pct", "SRIR_pct", "SIR_pct", "IRD_ms", "FSED_ms", "score_1_10"],
        "rows": {"5-E": [61.7, 79.4, 83.1, 1345, 4155, 4.43], "5-M": [45.6, 78.4, 77.1, 1453, 2735, 4.55],
                 "5-H": [34.1, 75.3, 73.0, 1527, 2020, 4.42]},
    },
}


def metadata(cmd):
    try:
        git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
        git += "-dirty" if dirty else ""
    except Exception:
        git = "unknown"
    return {"machine": f"Mac ({platform.machine()}), CPU only, no model run",
            "gpu": None, "python": platform.python_version(), "numpy": np.__version__, "kao_git": git,
            "command": cmd, "seed": 0, "seed_note": "bootstrap resampling seed",
            "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")}


def load(rel):
    return json.loads((ROOT / rel).read_text())


def boot_ci(x, rng, n=10000):
    x = np.asarray(x, float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def syncnet_table(rng):
    out = {}
    for name, (rel, what) in SYNCNET_SETS.items():
        d = load(rel)
        clips = [(c["name"], c["tracks"][0]) for c in d["clips"] if c.get("tracks")]
        c_vals = [t["lse_c"] for _, t in clips]
        d_vals = [t["lse_d"] for _, t in clips]
        out[name] = {"what": what, "file": rel, "n_clips": len(clips),
                     "resolution_wxh": [576, 576], "fps": 16,
                     "syncnet_conversion": "16 -> 25 fps by frame repetition (syncnet_python run_pipeline.py:267)",
                     "lse_c_mean": round(float(np.mean(c_vals)), 3), "lse_c_ci95": boot_ci(c_vals, rng),
                     "lse_d_mean": round(float(np.mean(d_vals)), 3), "lse_d_ci95": boot_ci(d_vals, rng),
                     "av_offset_frames_values": sorted(set(int(t["av_offset_frames"]) for _, t in clips))}
    # paired per clip (same face, voice and seed) against the released config
    ref = {c["name"]: c["tracks"][0] for c in load(SYNCNET_SETS["released_aura_1s_chunks_4steps"][0])["clips"]
           if c.get("tracks")}
    for name, (rel, _) in SYNCNET_SETS.items():
        if name == "released_aura_1s_chunks_4steps":
            continue
        cur = {c["name"]: c["tracks"][0] for c in load(rel)["clips"] if c.get("tracks")}
        common = sorted(set(ref) & set(cur))
        dc = [cur[k]["lse_c"] - ref[k]["lse_c"] for k in common]
        dd = [cur[k]["lse_d"] - ref[k]["lse_d"] for k in common]
        out[name]["paired_vs_released"] = {"n": len(common), "lse_c_delta_mean": round(float(np.mean(dc)), 3),
                                           "lse_c_delta_ci95": boot_ci(dc, rng),
                                           "lse_d_delta_mean": round(float(np.mean(dd)), 3),
                                           "lse_d_delta_ci95": boot_ci(dd, rng),
                                           "seed_floor_lse_c": 0.65,
                                           "seed_floor_source": "REPORT.md section 5 (released model, seeds 42 vs 1042)",
                                           "note": "differs from released in chunk size (0.5 vs 1 s), compile and "
                                                   "runtime patches at once; not a one-change comparison"}
    floor = {c["name"]: {k: c["tracks"][0][k] for k in ("lse_c", "lse_d", "av_offset_frames")}
             for c in load(SYNCNET_FLOOR)["clips"] if c["name"].startswith("ref_example")}
    return out, {"file": SYNCNET_FLOOR, "clips": floor,
                 "note": "syncnet_python's own real clip (data/example.avi); 'as_kao_16fps' = re-encoded to kao's "
                         "16 fps H.264 / 24 kHz format. The re-encode alone moves the AV offset from 3 to 6 frames, "
                         "so kao's offsets are not converted to an A/V skew in ms here."}


def hold_table():
    ld = load(LIVE_DUPLEX)
    live = {"file": LIVE_DUPLEX, "machine": ld["metadata"]["machine"], "config": "2 steps, 1 s chunks, face on GPU 0, "
            "Moshi on GPU 1, paced on Moshi's 80 ms clock, no network",
            "server_D_steady_s": {k: round(ld["D_s_steady"][k], 3) for k in ("n", "p50", "p95", "max")},
            "moshi_late_frames": ld["moshi_late_frames"], "moshi_frames": ld["moshi_compute_ms"]["n"]}
    calls = []
    for rel in CHROME_CALLS:
        d = load(rel)
        calls.append({"file": rel, "seconds_live": d["metadata"]["seconds_live"],
                      "server_D_s": {k: d["server_D_s"][k] for k in ("n", "p50", "p95", "max")},
                      "page_delay_needed_s": {k: d["delay_needed_s"][k] for k in ("p50", "p95", "max")},
                      "page_final_delay_s": round(d["final_delay_s"], 3),
                      "face_late_frames": d["face_late_frames"], "face_frames": d["face_frames"],
                      "moshi_late_frames": d["moshi_late_frames"], "rtt_ms_p50": d["rtt_ms"]["p50"]})
    return {"live_duplex_2xL40S": live,
            "app_1xH100_2steps_0p5s_chunks": {"config": "one H100, no Sage, compile, 2 steps, 0.5 s chunks, websocket "
                                                        "+ H.264 to headless Chrome on the Mac over home 5 GHz Wi-Fi",
                                              "calls": calls,
                                              "server_D_p50_median_over_calls": float(np.median(
                                                  [c["server_D_s"]["p50"] for c in calls])),
                                              "page_final_delay_range_s": [min(c["page_final_delay_s"] for c in calls),
                                                                           max(c["page_final_delay_s"] for c in calls)]}}


def idle_table():
    rows = {}
    for rel in IDLE_FACE:
        d = load(rel)
        for seed, s in d["seeds"].items():
            mm = s["mouth_motion"]
            rows[f"{rel}#seed{seed}"] = {"mouth_motion_silence_over_speech_mean": round(mm["silence_over_speech_mean"], 3)}
    return {"what": "mouth-region motion during Moshi silence divided by motion during speech (bench/idle_face.py); "
                    "the closest kao number to THEval's 'Silent Lip Stability'", "rows": rows}


def derived_reply_onset(hold):
    """Published Moshi FDB turn latency + kao's server-side hold. A sum across experiments, not a measurement."""
    fdb = PUBLISHED["fdb_v1_moshi"]["rows"]
    lat = {"Lin et al. harness": fdb["Moshi (Lin et al., arXiv 2503.04721v3 Table III; repo README)"][6],
           "Kyutai harness": fdb["Moshi (Kyutai, arXiv 2606.11167 Table 1; 3 s silence prepended, BC script resample "
                                 "bug fixed)"][6]}
    holds = {"2xL40S live_duplex server D p50": hold["live_duplex_2xL40S"]["server_D_steady_s"]["p50"],
             "1xH100 app server D p50 (median of 3 calls)":
                 hold["app_1xH100_2steps_0p5s_chunks"]["server_D_p50_median_over_calls"]}
    rows = {f"{h} + Moshi FDB v1 turn latency ({k})": round(hv + lv, 3)
            for k, lv in lat.items() for h, hv in holds.items()}
    return {"what": "DERIVED: Moshi reply onset on the input timeline (published mean) + kao's voice hold (measured "
                    "p50). Excludes network one-way time and the page's extra margin. Compare with human turn gaps "
                    "only as an order of magnitude.", "rows_s": rows,
            "page_hold_note": "The page's final hold in the 3 calm H100 calls was "
                              f"{hold['app_1xH100_2steps_0p5s_chunks']['page_final_delay_range_s']} s, larger than "
                              "the server D because it covers network jitter too."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/benchmark_scorecard_inputs.json")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    sync, floor = syncnet_table(rng)
    hold = hold_table()
    out = {"what": "kao measurements (existing result files) placed next to published benchmark numbers; no new "
                   "measurement. See docs/research/benchmarks.md for what is and is not comparable.",
           "metadata": metadata(" ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:])),
           "kao_face_syncnet_on_kao_qset": sync, "syncnet_floor_real_clip": floor,
           "kao_voice_hold": hold, "kao_idle_mouth": idle_table(),
           "derived_reply_onset_as_heard": derived_reply_onset(hold),
           "published": PUBLISHED,
           "comparability": {
               "face": "kao's 12 clips are not the AURA paper's Hallo3/CelebV-HQ test inputs (those audio tracks are "
                       "internal/TTS and the clip list is unpublished), so kao's LSE-C is NOT a row of AURA Table 1.",
               "voice": "kao runs stock kyutai/moshiko-pytorch-bf16, so the published Moshi rows describe kao's voice "
                        "model; kao's own server path and voice hold have not been run through any voice benchmark."}}
    path = ROOT / args.out
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    for k, v in sync.items():
        print(f"  {k}: LSE-C {v['lse_c_mean']} {v['lse_c_ci95']}  LSE-D {v['lse_d_mean']} {v['lse_d_ci95']}"
              + (f"  paired dLSE-C {v['paired_vs_released']['lse_c_delta_mean']} "
                 f"{v['paired_vs_released']['lse_c_delta_ci95']}" if "paired_vs_released" in v else ""))
    for k, v in out["derived_reply_onset_as_heard"]["rows_s"].items():
        print(f"  {k}: {v} s")
    return out


if __name__ == "__main__":
    o = main()
    s = o["kao_face_syncnet_on_kao_qset"]
    # self-checks: the reference mean must match results/quality_summary_v1.json (computed independently earlier)
    q = load("results/quality_summary_v1.json")["configs"]["ref"]
    assert abs(s["released_aura_1s_chunks_4steps"]["lse_c_mean"] - q["lse_c"]["mean"]) < 1e-3, "LSE-C ref mismatch"
    assert abs(s["released_aura_1s_chunks_4steps"]["lse_d_mean"] - q["lse_d"]["mean"]) < 1e-3, "LSE-D ref mismatch"
    assert all(v["n_clips"] == 12 for v in s.values()), "expected 12 clips per config"
    assert all(v["paired_vs_released"]["n"] == 12 for k, v in s.items() if k != "released_aura_1s_chunks_4steps")
    for v in s.values():
        assert v["lse_c_ci95"][0] <= v["lse_c_mean"] <= v["lse_c_ci95"][1]
    h = o["kao_voice_hold"]
    assert 1.5 < h["live_duplex_2xL40S"]["server_D_steady_s"]["p50"] < 2.5
    assert all(c["server_D_s"]["p50"] < 1.5 for c in h["app_1xH100_2steps_0p5s_chunks"]["calls"])
    assert all(r > 0.7 for r in o["derived_reply_onset_as_heard"]["rows_s"].values())
    print("self-checks passed")
