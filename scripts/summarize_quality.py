"""Summarise the quality set: lip-sync (SyncNet LSE-C/LSE-D/offset) and the sharpness proxy per configuration,
as paired differences vs the released model on the same clip, with bootstrap 95% CIs, plus the seed floor.

Inputs: results/qset_<tag>.json (bench/quality_set.py: clip list + sharpness) and results/syncnet_qset_<cfg>.json
(bench/syncnet_eval.py, one per configuration). Output: results/quality_summary_<tag>.json.
Seed floor: for the released model, |metric(seed 42) - metric(seed 1042)| on the same face and voice, i.e. how much
two equally valid samples of the same pipeline differ.

Usage: .venv/bin/python scripts/summarize_quality.py --tag v1
"""

import argparse
import json
import os

import numpy as np

CONFIGS = ["ref", "vae", "sage", "steps3", "steps2"]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def load(tag):
    q = json.load(open(f"results/qset_{tag}.json"))
    table = {}
    for cfg in CONFIGS:
        path = f"results/syncnet_qset_{cfg}.json"
        if cfg not in q["configs"] or not os.path.exists(path):
            continue
        sync = {os.path.basename(c["input"])[:-4]: c for c in json.load(open(path))["clips"]}
        rows = {}
        for c in q["configs"][cfg]["clips"]:
            s = sync.get(c["clip"])
            tr = max(s["tracks"], key=lambda t: t["frames"]) if s and s.get("tracks") else None
            rows[c["clip"]] = {"sharpness": c["sharpness"], "lse_c": tr["lse_c"] if tr else None,
                               "lse_d": tr["lse_d"] if tr else None, "offset": tr["av_offset_frames"] if tr else None}
        table[cfg] = {"steps": q["configs"][cfg]["steps"], "rows": rows}
    return q, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    args = p.parse_args()
    q, table = load(args.tag)
    ref = table["ref"]["rows"]
    out = {"tag": args.tag, "inputs": q["config"], "sharpness_note": q["sharpness_note"], "configs": {}}
    for cfg, t in table.items():
        clips = [k for k in t["rows"] if t["rows"][k]["lse_c"] is not None and ref.get(k, {}).get("lse_c") is not None]
        summ = {"steps": t["steps"], "n_clips_scored": len(clips), "n_clips": len(t["rows"])}
        for m in ("lse_c", "lse_d", "sharpness"):
            vals = [t["rows"][k][m] for k in clips]
            deltas = [t["rows"][k][m] - ref[k][m] for k in clips]
            summ[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                       "paired_delta_vs_ref_mean": float(np.mean(deltas)),
                       "paired_delta_vs_ref_ci95": boot_ci(deltas) if cfg != "ref" else [0.0, 0.0]}
        summ["offsets_frames"] = sorted({t["rows"][k]["offset"] for k in clips})
        out["configs"][cfg] = summ
    # Seed floor on the released model: pairs (image, audio) differing only by seed.
    pairs = {}
    for k, v in ref.items():
        base = k.rsplit("_s", 1)[0]
        pairs.setdefault(base, []).append(v)
    floor = {}
    for m in ("lse_c", "lse_d", "sharpness"):
        d = [abs(a[m] - b[m]) for a, b in (v for v in pairs.values() if len(v) == 2) if a[m] is not None and b[m] is not None]
        floor[m] = {"mean_abs_seed_diff": float(np.mean(d)) if d else None, "n_pairs": len(d)}
    out["seed_floor_ref"] = floor
    with open(f"results/quality_summary_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'config':8s} {'steps':14s} {'n':>3s} {'LSE-C':>7s} {'dC vs ref [95% CI]':>26s} {'LSE-D':>7s} {'sharp':>7s} {'dSharp':>8s}")
    for cfg, s in out["configs"].items():
        c, d, sh = s["lse_c"], s["lse_d"], s["sharpness"]
        ci = c["paired_delta_vs_ref_ci95"]
        print(f"{cfg:8s} {str(s['steps']):14s} {s['n_clips_scored']:3d} {c['mean']:7.3f} "
              f"{c['paired_delta_vs_ref_mean']:+7.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] {d['mean']:7.3f} {sh['mean']:7.1f} "
              f"{sh['paired_delta_vs_ref_mean']:+8.1f}")
    print("seed floor (released, |seed42 - seed1042|):", {k: round(v["mean_abs_seed_diff"], 3) for k, v in floor.items()
                                                          if v["mean_abs_seed_diff"] is not None})
    return out


if __name__ == "__main__":
    ci = boot_ci([1.0, 1.0, 1.0])
    assert ci == [1.0, 1.0]
    out = main()
    assert "ref" in out["configs"] and out["configs"]["ref"]["lse_c"]["paired_delta_vs_ref_mean"] == 0.0
    print("ok")
