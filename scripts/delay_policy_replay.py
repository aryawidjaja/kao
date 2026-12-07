"""Replay voice-delay policies on recorded face-frame arrivals (no GPU, no network): which policy holds the voice
least while keeping face frames on time? Arrivals come from app smoke results (face.chunks[].arrived_after_audio0_s;
the 8 frames of a chunk arrive together). Frame k needs hold = arrival - k/16 s.

  current: page rule (app/web/app.js adapt): max need in last 10 s + 0.35 s, grow at once on a late frame, cap 3.5 s
           (shrinking modelled without its 10 s hold-off and pause wait, so this is optimistic for it)
  (q, window, margin, cap): q-th percentile of needs in the last `window` s + margin, capped

    python3 scripts/delay_policy_replay.py --out results/delay_policy_replay.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

FILES = ["results/app_smoke_20261129_1342_fpb2w2.json", "results/app_smoke_20261128_1722_fpb2w2.json",
         "results/app_smoke_20261129_1342_fpb2w2_slow600k.json"]
POLICIES = ["current", (90, 20, 0.2, 2.5), (95, 20, 0.2, 2.5), (95, 20, 0.3, 2.5), (99, 20, 0.2, 2.5)]


def frames(f):
    fr = []
    for ch in json.load(open(f))["face"]["chunks"]:
        for k in range(ch["frames"]):
            a = ch["arrived_after_audio0_s"]
            fr.append((a, a - (ch["first_frame"] + k) / 16))
    return sorted(fr)


def run(fr, policy, d0=2.2):
    d, hist, late, ds = d0, [], 0, []
    for t, need in fr:
        late += need > d
        hist.append((t, need))
        if policy == "current":
            target = max(n for tt, n in hist if t - tt <= 10) + 0.35
            if need > d - 0.05:
                d = max(d, target)
            elif target < d - 0.15:
                d = target
            d = min(d, 3.5)
        else:
            q, win, m, cap = policy
            w = [n for tt, n in hist if t - tt <= win]
            if len(w) >= 8:
                d = min(cap, max(0.5, float(np.percentile(w, q)) + m))
        ds.append(d)
    return {"late": int(late), "frames": len(fr), "late_pct": round(100 * late / len(fr), 1),
            "mean_hold_s": round(float(np.mean(ds)), 3), "max_hold_s": round(float(np.max(ds)), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {f: {str(p): run(frames(f), p) for p in POLICIES} for f in FILES}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"results": res, "start_hold_s": 2.2, "note": __doc__}, indent=1))
    assert all(r["frames"] > 0 for v in res.values() for r in v.values())
    print("ok")
