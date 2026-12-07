"""Replay the page's voice-delay rule (app/web/app.js adapt) and variants on recorded face-frame arrivals from real
one-H100 calls without Sage (no GPU, no network). Question: which rule holds Moshi's voice least while keeping face
frames on time, and does one slow chunk set D for the rest of a call (the 2026-12-04 live result)?

Arrivals: test_client calls record face.chunks[].arrived_after_audio0_s (the frames of a chunk arrive together);
frame k needs hold = arrival - k / fps. A frame is late if its need is above the D in force when it arrives.

The page rule, modelled step for step, per arriving frame:
  r = pct-th percentile of needs in the last `window` s, target = r + margin
  urgent: need > D + urgent      -> D = max(D, target, grow_to)        at once  (grow_to: need + margin in the page)
  grow:   target > D + 0.05      -> D = target                         at the next pause (modelled: `pause_s` later)
  shrink: target < D - 0.15, `holdoff` s since the last growth and `window` s of history -> D = target at a pause
Start: the server's start_delay_s (2.2 s in these calls), as the page does. Cap 3.5 s (D_MAX_AUTO).

Variants change one thing each: the urgent threshold, what an urgent growth grows to, the shrink hold-off, the
start value. Metrics per call: mean D over the call, D at the end, late frames, late events (distinct late chunks: one
visible stutter each).

    python3 scripts/delay_policy_replay2.py --out results/delay_policy_replay2.json
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

# one H100, no Sage, H.264, full link speed (the _slow calls emulate 600 kbit/s and are kept as a stress set)
CALLS = ["results/ab_20261202_0026_A1.json", "results/ab_20261202_0026_A2.json", "results/ab_20261202_0026_F1.json",
         "results/ab_20261202_0026_F2.json", "results/ab_20261202_0026_H1.json", "results/ab_20261202_0026_H2.json",
         "results/diag_20261202_0013_D1.json", "results/diag_20261202_0013_D2.json",
         "results/diag_20261202_0013_D3.json", "results/diag_20261202_0013_D4.json",
         "results/chrome_s2_20261202_0119_H1.json", "results/chrome_s2_20261204_1903_H1.json"]
STRESS = ["results/ab_20261202_0026_H_slow.json"]

BASE = {"pct": 0.95, "window": 20.0, "margin": 0.2, "urgent": 0.15, "grow_to": "need", "holdoff": 20.0,
        "start": None, "pause_s": 1.0, "cap": 3.5,
        "holdoff_old": 10.0, "min_hist": 20.0}
VARIANTS = {
    "page_now": {},
    "old_rule_max10_035": {"old": True},  # with its 10 s hold-off after a growth
    "old_rule_no_holdoff": {"old": True, "holdoff_old": 0.0},
    "urgent_0.3": {"urgent": 0.3},
    "urgent_0.5": {"urgent": 0.5},
    "urgent_to_target": {"grow_to": "target"},
    "urgent_0.3_to_target": {"urgent": 0.3, "grow_to": "target"},
    "holdoff_5": {"holdoff": 5.0},
    "start_1.2": {"start": 1.2},
    "urgent_0.3_to_target_holdoff_5": {"urgent": 0.3, "grow_to": "target", "holdoff": 5.0},
    "urgent_0.3_to_target_holdoff_5_start_1.2": {"urgent": 0.3, "grow_to": "target", "holdoff": 5.0, "start": 1.2},
    "start_1.4": {"start": 1.4},
    "start_1.6": {"start": 1.6},
    "window_10": {"window": 10.0, "holdoff": 10.0, "min_hist": 10.0},
    "start_1.4_window_10": {"start": 1.4, "window": 10.0, "holdoff": 10.0, "min_hist": 10.0},
    "start_1.6_window_10": {"start": 1.6, "window": 10.0, "holdoff": 10.0, "min_hist": 10.0},
    "min_hist_5": {"min_hist": 5.0},
    "min_hist_3": {"min_hist": 3.0},
    "min_hist_2": {"min_hist": 2.0},
    "min_hist_5_holdoff_10": {"min_hist": 5.0, "holdoff": 10.0},
    "window_10_min_hist_5": {"window": 10.0, "holdoff": 10.0, "min_hist": 5.0},
    "start_1.6_min_hist_5_holdoff_10": {"start": 1.6, "min_hist": 5.0, "holdoff": 10.0},
    "start_1.4_window_10_margin_0.3": {"start": 1.4, "window": 10.0, "holdoff": 10.0, "min_hist": 10.0, "margin": 0.3},
}


def load(f):
    d = json.load(open(f))
    fps = d["face"].get("fps", 16)
    rows = []
    for ch in d["face"]["chunks"]:
        a = ch["arrived_after_audio0_s"]
        for k in range(ch["frames"]):
            rows.append((a, a - (ch["first_frame"] + k) / fps, ch["r"]))
    rows.sort()
    return rows, d["server_ready"].get("start_delay_s", 2.2), d.get("seconds_streamed")


def replay(rows, start, p):
    d = p["start"] if p["start"] is not None else start
    hist, pending, last_grow, ds, late, late_chunks = [], None, -1e9, [], 0, set()
    t_first = rows[0][0]
    for t, need, chunk in rows:
        if pending is not None and t >= pending[0]:  # a pause came: apply the pending change
            d, pending = pending[1], None
        if need > d:
            late += 1
            late_chunks.add(chunk)
        hist.append((t, need))
        w = sorted(n for tt, n in hist if t - tt <= (10.0 if p.get("old") else p["window"]))
        if p.get("old"):  # max over 10 s + 0.35 s; grow at once on any late frame, shrink in pauses
            target = w[-1] + 0.35
            if need > d - 0.05:
                if target > d:
                    last_grow = t
                d, pending = min(p["cap"], max(d, target)), None
            elif target < d - 0.15 and t - last_grow > p["holdoff_old"]:
                pending = (pending[0] if pending else t + p["pause_s"], min(p["cap"], target))
        else:
            r = w[min(len(w) - 1, int(p["pct"] * len(w)))]
            target = r + p["margin"]
            if need > d + p["urgent"]:
                last_grow = t
                g = need + p["margin"] if p["grow_to"] == "need" else target
                d, pending = min(p["cap"], max(d, target, g)), None
            elif target > d + 0.05:
                last_grow = t
                pending = (pending[0] if pending else t + p["pause_s"], min(p["cap"], target))
            elif target < d - 0.15 and t - last_grow > p["holdoff"] and t - t_first > p["min_hist"]:
                # the page sets the new D now; the audio worklet moves to it in the next pause (not postponed again)
                pending = (pending[0] if pending else t + p["pause_s"], min(p["cap"], target))
        ds.append(d)
    return {"frames": len(rows), "late_frames": late, "late_pct": round(100 * late / len(rows), 2),
            "late_events": len(late_chunks), "mean_D_s": round(float(np.mean(ds)), 3),
            "final_D_s": round(ds[-1], 3), "max_D_s": round(max(ds), 3)}


def pooled(per_call):
    f = sum(r["frames"] for r in per_call)
    return {"calls": len(per_call), "frames": f, "late_frames": sum(r["late_frames"] for r in per_call),
            "late_pct": round(100 * sum(r["late_frames"] for r in per_call) / f, 2),
            "late_events": sum(r["late_events"] for r in per_call),
            "mean_D_s": round(float(np.average([r["mean_D_s"] for r in per_call], weights=[r["frames"] for r in per_call])), 3),
            "final_D_s_median": round(float(np.median([r["final_D_s"] for r in per_call])), 3),
            "final_D_s_max": round(max(r["final_D_s"] for r in per_call), 3)}


def main(out=""):
    data = {f: load(f) for f in CALLS + STRESS}
    needs = {f: {"need_p50": round(float(np.percentile([n for _, n, _ in r], 50)), 3),
                 "need_p95": round(float(np.percentile([n for _, n, _ in r], 95)), 3),
                 "need_max": round(max(n for _, n, _ in r), 3), "seconds": s} for f, (r, _, s) in data.items()}
    res = {}
    for name, v in VARIANTS.items():
        p = {**BASE, **v}
        per = {f: replay(data[f][0], data[f][1], p) for f in CALLS}
        res[name] = {"params": v, "pooled": pooled(list(per.values())),
                     "pooled_no_stall": pooled([per[f] for f in CALLS if needs[f]["need_max"] < 2.0]), "per_call": per,
                     "stress": {f: replay(data[f][0], data[f][1], p) for f in STRESS}}
    for name, r in res.items():
        a, b = r["pooled"], r["pooled_no_stall"]
        print(f"{name:42s} all: late {a['late_pct']:5.2f}% ev {a['late_events']:3d} meanD {a['mean_D_s']:.3f} finalD {a['final_D_s_median']:.3f}"
              f" | no-stall ({b['calls']}): late {b['late_pct']:5.2f}% ev {b['late_events']:3d} meanD {b['mean_D_s']:.3f} finalD {b['final_D_s_median']:.3f}")
    if out:
        Path(out).write_text(json.dumps({
            "results": res, "needs": needs, "base_params": BASE,
            "metadata": {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                         "machine": "Mac (replay only, no GPU)", "command": f"python3 scripts/delay_policy_replay2.py --out {out}",
                         "inputs": "one-H100 no-Sage H.264 calls (test_client), 384x384 face at 16 fps, 0.5 s chunks",
                         "note": __doc__}}, indent=1))
        print("wrote", out)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = main(a.out)
    # self-checks: a frame needing more than D is late; the page rule grows to need + margin on a stall
    rows = [(1.0 + i / 16, 0.8, i // 8) for i in range(40)] + [(3.6, 1.6, 5)]
    r = replay(rows, 1.0, {**BASE})
    assert r["late_frames"] == 1 and r["final_D_s"] == 1.8, r
    r = replay(rows, 1.0, {**BASE, "grow_to": "target"})
    assert r["late_frames"] == 1 and r["final_D_s"] < 1.8, r
    assert all(v["pooled"]["frames"] > 0 for v in res.values())
    print("ok")
