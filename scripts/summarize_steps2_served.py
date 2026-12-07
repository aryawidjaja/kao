"""Summarise 2 vs 4 steps in the served configuration (bench/quality_served_steps.py + bench/syncnet_eval.py).

Paired per clip (same image, audio, seed): delta = metric(s2) - metric(s4), mean and bootstrap 95% CI over the
12 clips (boot_ci from scripts/summarize_quality.py). Seed floor (4 steps against itself): per (image, audio),
delta = metric(s4, seed 1042) - metric(s4, seed 42), same statistics over 6 pairs, plus the mean absolute difference
(the statistic results/quality_summary_v1.json calls the seed floor). Matched-input distances (latent rel L1, PSNR,
SSIM) of s2 vs s4 with the same seed are set against s4 seed 1042 vs s4 seed 42.

Usage: .venv/bin/python scripts/summarize_steps2_served.py --tag l40s_fpb2w2_steps2 \
           --sync-s4 results/syncnet_qset_fpb2w2_s4.json --sync-s2 results/syncnet_qset_fpb2w2_s2.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_quality import boot_ci  # noqa: E402

PER_CLIP = ("sharpness", "seam_ratio", "frame_diff_centre", "jitter_centre", "lse_c", "lse_d")
MATCHED = ("latent_rel_l1_mean", "psnr_db_mean", "psnr_centre_db_mean", "ssim_mean", "ssim_centre_mean")


def sync_table(path):
    rows = {}
    for c in json.load(open(path))["clips"]:
        tr = max(c["tracks"], key=lambda t: t["frames"]) if c.get("tracks") else None
        rows[os.path.basename(c["input"])[:-4]] = tr
    return rows


def stats(x):
    x = [float(v) for v in x]
    return {"mean": float(np.mean(x)), "ci95": boot_ci(x), "n": len(x)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--sync-s4", required=True)
    p.add_argument("--sync-s2", required=True)
    args = p.parse_args()
    q = json.load(open(f"results/quality_{args.tag}.json"))
    sync = {"s4": sync_table(args.sync_s4), "s2": sync_table(args.sync_s2)}
    table = {}
    for arm in ("s4", "s2"):
        for c in q["clips"][arm]:
            tr = sync[arm].get(c["clip"])
            table[(arm, c["clip"])] = {**{k: c[k] for k in PER_CLIP[:4]},
                                       "lse_c": tr["lse_c"] if tr else None, "lse_d": tr["lse_d"] if tr else None,
                                       "offset": tr["av_offset_frames"] if tr else None}
    stems = [c["clip"] for c in q["clips"]["s4"]]
    scored = [s for s in stems if table[("s4", s)]["lse_c"] is not None and table[("s2", s)]["lse_c"] is not None]
    seeds = q["config"]["seeds"].split(",")
    bases = sorted({s.rsplit("_s", 1)[0] for s in stems})
    out = {"tag": args.tag, "source": f"results/quality_{args.tag}.json", "syncnet": [args.sync_s4, args.sync_s2],
           "served_configuration": q["served_configuration"], "metadata_generation": q["metadata"],
           "n_clips": len(stems), "n_clips_syncnet_scored": len(scored), "per_metric": {}, "matched_input": {}}
    for m in PER_CLIP:
        clips = scored if m.startswith("lse") else stems
        floor_pairs = [(f"{b}_s{seeds[0]}", f"{b}_s{seeds[1]}") for b in bases]
        floor_pairs = [(a, b) for a, b in floor_pairs if a in clips and b in clips]
        out["per_metric"][m] = {
            "s4_mean": float(np.mean([table[("s4", s)][m] for s in clips])),
            "s2_mean": float(np.mean([table[("s2", s)][m] for s in clips])),
            "paired_delta_s2_minus_s4": stats([table[("s2", s)][m] - table[("s4", s)][m] for s in clips]),
            "seed_floor_s4_delta_1042_minus_42": stats([table[("s4", b)][m] - table[("s4", a)][m] for a, b in floor_pairs]),
            "seed_floor_s4_mean_abs": float(np.mean([abs(table[("s4", b)][m] - table[("s4", a)][m]) for a, b in floor_pairs])),
            "seed_floor_s2_mean_abs": float(np.mean([abs(table[("s2", b)][m] - table[("s2", a)][m]) for a, b in floor_pairs])),
            "per_clip": {s: {"s4": table[("s4", s)][m], "s2": table[("s2", s)][m]} for s in clips}}
    out["offsets_frames"] = {arm: sorted({table[(arm, s)]["offset"] for s in scored}) for arm in ("s4", "s2")}
    for m in MATCHED:
        out["matched_input"][m] = {
            "s2_vs_s4_same_seed": stats([r[m] for r in q["pairs"]["s2_vs_s4_same_seed"]]),
            "s4_seed_floor": stats([r[m] for r in q["pairs"]["s4_seed_floor"]]),
            "s2_seed_pair": stats([r[m] for r in q["pairs"]["s2_seed_pair"]])}
    out["numeric_floor_s4_rerun"] = {k: v for k, v in q["numeric_floor_s4_rerun"].items() if k != "latent_rel_l1_per_chunk"}
    path = f"results/quality_{args.tag}_summary.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'metric':18s} {'s4':>8s} {'s2':>8s} {'d(s2-s4) [95% CI]':>28s} {'seed floor d [95% CI]':>28s} {'|floor|':>8s}")
    for m, r in out["per_metric"].items():
        d, fl = r["paired_delta_s2_minus_s4"], r["seed_floor_s4_delta_1042_minus_42"]
        print(f"{m:18s} {r['s4_mean']:8.3f} {r['s2_mean']:8.3f} {d['mean']:+8.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"
              f"   {fl['mean']:+8.3f} [{fl['ci95'][0]:+.3f},{fl['ci95'][1]:+.3f}] {r['seed_floor_s4_mean_abs']:8.3f}")
    for m, r in out["matched_input"].items():
        a, b = r["s2_vs_s4_same_seed"], r["s4_seed_floor"]
        print(f"{m:20s} s2 vs s4 {a['mean']:.4f} [{a['ci95'][0]:.4f},{a['ci95'][1]:.4f}]  "
              f"seed floor {b['mean']:.4f} [{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}]")
    print("offsets", out["offsets_frames"], "scored", len(scored), "/", len(stems))
    print("wrote", path)
    return out


if __name__ == "__main__":
    s = stats([1.0, 1.0])
    assert s["mean"] == 1.0 and s["ci95"] == [1.0, 1.0]
    out = main()
    assert out["n_clips"] == 12 and out["n_clips_syncnet_scored"] >= 10
    assert out["per_metric"]["sharpness"]["paired_delta_s2_minus_s4"]["n"] == 12
    print("ok")
