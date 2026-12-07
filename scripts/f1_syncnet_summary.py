"""F1 SyncNet summary: per-set LSE-C / LSE-D on kao-val-100 (bench/modal_f1.py) from the shard files
results/syncnet_f1_<set>_<k>.json, longest face track per clip (as bench/f1_metrics.py score does), with bootstrap 95%
CIs over clips and paired differences against config a (AURA's released 1 s chunks, 4 steps). Runs on the Mac: reads
JSON only, no model.

    nice -n 10 .venv/bin/python scripts/f1_syncnet_summary.py
"""
import glob
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

SETS = {"real": "Hallo3 clips with their own audio (not the generated audio)",
        "a": "1 s chunks, 4 steps (AURA as released, kao runtime changes)",
        "b": "0.5 s chunks (fpb2w2), 2 steps (kao's served face)",
        "c": "as a, seed 1042 (seed floor)",
        "d": "0.5 s chunks (fpb2w2), 4 steps"}


def rows(s):
    out, n_clips = {}, 0
    for f in sorted(glob.glob(f"results/syncnet_f1_{s}_*.json")):
        for c in json.load(open(f))["clips"]:
            n_clips += 1
            if c.get("tracks"):
                t = max(c["tracks"], key=lambda t: t["frames"])
                out[c["name"]] = (t["lse_c"], t["lse_d"])
    return out, n_clips


def ci(v, rng, n=10000):
    v = np.asarray(v, float)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 3), "ci95": [round(float(np.percentile(b, 2.5)), 3),
                                                        round(float(np.percentile(b, 97.5)), 3)], "n": int(len(v))}


def main():
    rng = np.random.default_rng(0)
    res = {"what": "SyncNet (syncnet_python @907c0b5, bench/syncnet_eval.py) on kao-val-100: first 100 ids of "
                   "kyutai/AURA-Dataset aura-1.3b validation with a Hallo3 clip; generated sets use the dataset's 10 s "
                   "speech WAV, reference = Hallo3 frame 0, prompt 'a person is talking', 157 frames at 16 fps, L40S. "
                   "Clips with no face track of >= 100 frames have no score.",
           "sets": {}, "paired_vs_a": {}}
    data = {}
    for s, desc in SETS.items():
        r, n = rows(s)
        if not n:
            continue
        data[s] = r
        res["sets"][s] = {"desc": desc, "clips_scored": len(r), "clips_total": n,
                          "lse_c": ci([v[0] for v in r.values()], rng), "lse_d": ci([v[1] for v in r.values()], rng)}
    for s in data:
        if s in ("a", "real") or "a" not in data:
            continue
        both = sorted(set(data[s]) & set(data["a"]))
        res["paired_vs_a"][s] = {"lse_c": ci([data[s][i][0] - data["a"][i][0] for i in both], rng),
                                 "lse_d": ci([data[s][i][1] - data["a"][i][1] for i in both], rng)}
    try:
        git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git = "unknown"
    res["metadata"] = {"machine": f"Mac ({platform.machine()}), CPU only, no model run", "gpu": None,
                       "python": platform.python_version(), "numpy": np.__version__, "kao_git": git,
                       "seed": 0, "seed_note": "bootstrap resampling seed",
                       "command": " ".join(["python"] + sys.argv),
                       "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/f1_syncnet_summary.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main()
    for s, v in r["sets"].items():
        print(s, v["clips_scored"], "/", v["clips_total"], v["lse_c"], v["lse_d"])
    for s, v in r["paired_vs_a"].items():
        print("paired", s, "- a", v)
    assert r["sets"], "no SyncNet shards found"
    assert all(v["clips_total"] == 100 for v in r["sets"].values()), {s: v["clips_total"] for s, v in r["sets"].items()}
    assert all(v["clips_scored"] >= 90 for v in r["sets"].values())
    print("ok")
