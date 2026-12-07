"""Pilot 1 summary: reads results/pilot_stage1_train_{control,student}.json (+ eval JSON if present), writes
results/pilot_stage1_summary.json and two figures. Local, matplotlib only, no models.

  figures/pilot_stage1_loss.png     training loss per step (raw, faint) and its 8-step moving mean, both arms
  figures/pilot_stage1_heldout.png  held-out inference-like x0 MSE per noise level, step 0 vs final, both arms
Usage: nice -n 10 .venv/bin/python train/pilot_report.py
"""

import json
import os

import numpy as np

COLORS = {"control": "#257de0", "student": "#f47230"}  # reference palette slots 1-2 (light), validated pair
LABELS = {"control": "control (4-latent chunk, 1.0 s)", "student": "student (1-latent chunk, 0.25 s)"}
LEVELS = ("1000", "745", "498", "255")


def load(path):
    with open(path) as f:
        return json.load(f)


def by_prompt(run, meta_rows, tag, key):
    src = {r["id"]: r["prompt_source"] for r in meta_rows}
    ids = run["data"]["held_out_ids"]
    vals = run["held_out"][tag]["per_clip"]["infer_like"][key] if key != "mixed" else run["held_out"][tag]["per_clip"]["mixed"]
    out = {}
    for s in ("generic", "caption"):
        v = [x for i, x in zip(ids, vals) if src.get(i) == s]
        out[s] = {"n": len(v), "mean": float(np.mean(v)) if v else None}
    return out


def main(meta_path=None):
    runs = {a: load(f"results/pilot_stage1_train_{a}.json") for a in ("control", "student")}
    meta = [json.loads(line) for line in open(meta_path)] if meta_path and os.path.exists(meta_path) else []
    s = {"what": "pilot1 summary (derived from the files listed in sources)",
         "sources": [f"results/pilot_stage1_train_{a}.json" for a in runs], "arms": {}}
    for a, r in runs.items():
        h0, h1 = r["held_out"]["step0"]["summary"], r["held_out"]["final"]["summary"]
        losses = [x["loss"] for x in r["log"]]
        s["arms"][a] = {
            "steps_done": r["steps_done"], "clip_passes": r["steps_done"] * r["config"]["batch"],
            "train_s": r["train_s"], "s_per_step_median": float(np.median([x["step_s"] for x in r["log"]])),
            "train_loss_first8_mean": float(np.mean(losses[:8])), "train_loss_last8_mean": float(np.mean(losses[-8:])),
            "held_out_step0": {"mixed": h0["mixed_mean"], **h0["infer_like_mean"], "avg4": h0["infer_like_avg4"]},
            "held_out_final": {"mixed": h1["mixed_mean"], **h1["infer_like_mean"], "avg4": h1["infer_like_avg4"]},
            "final_minus_step0_bootstrap": r.get("final_minus_step0"),
        }
        if meta:
            s["arms"][a]["held_out_by_prompt_source"] = {
                tag: {k: by_prompt(r, meta, tag, k) for k in ("mixed", *LEVELS)} for tag in ("step0", "final")}
    c, u = s["arms"]["control"], s["arms"]["student"]
    s["student_over_control"] = {
        tag: {k: u[f"held_out_{tag}"][k] / c[f"held_out_{tag}"][k] for k in ("mixed", *LEVELS, "avg4")}
        for tag in ("step0", "final")}
    # gap closed: fraction of the step-0 student-control gap removed by training (per level)
    s["gap_closed_fraction"] = {
        k: (u["held_out_step0"][k] - u["held_out_final"][k]) / (u["held_out_step0"][k] - c["held_out_step0"][k])
        for k in (*LEVELS, "avg4") if u["held_out_step0"][k] != c["held_out_step0"][k]}
    # paired student - control on the same held-out clips, final
    ids_c, ids_u = runs["control"]["data"]["held_out_ids"], runs["student"]["data"]["held_out_ids"]
    assert ids_c == ids_u
    rng = np.random.default_rng(0)
    pair = {}
    for k in LEVELS:
        d = np.asarray(runs["student"]["held_out"]["final"]["per_clip"]["infer_like"][k]) / \
            np.asarray(runs["control"]["held_out"]["final"]["per_clip"]["infer_like"][k])
        bs = [np.exp(np.log(d[rng.integers(0, len(d), len(d))]).mean()) for _ in range(2000)]
        pair[k] = {"geo_mean_ratio": float(np.exp(np.log(d).mean())),
                   "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(d))}
    s["final_student_over_control_per_clip"] = pair
    for tag in ("v1a", "v1b"):  # the eval ran in two parts (student weights were ready later)
        path = f"results/pilot_stage1_eval_{tag}.json"
        if not os.path.exists(path):
            continue
        ev = load(path)
        s["sources"].append(path)
        s.setdefault("generation", {}).update(
            {n: {**v["mean"], "dit_ms_per_chunk_eager_p50": v["dit_ms_per_chunk_eager_steady"]["p50"]}
             for n, v in ev["configs"].items()})
        if "timing_compiled_fpb1w4" in ev:
            t = ev["timing_compiled_fpb1w4"]
            s["dit_compiled_fpb1w4"] = {k: t[k]["dit_ms_per_chunk_steady"] for k in t if k.startswith("steps")}
    sync = "results/syncnet_pilot1_eval.json"
    if os.path.exists(sync):
        sy = load(sync)
        s["sources"].append(sync)
        per = {}
        for cl in sy["clips"]:
            name = cl["name"].split("__")[0]
            tr = max(cl.get("tracks", []), key=lambda t: t["frames"], default=None)
            per.setdefault(name, []).append(None if tr is None else (tr["lse_c"], tr["lse_d"], tr["av_offset_frames"]))
        s["syncnet"] = {n: {"n": len(v), "n_scored": sum(x is not None for x in v),
                            "lse_c_mean": float(np.mean([x[0] for x in v if x])) if any(v) else None,
                            "lse_d_mean": float(np.mean([x[1] for x in v if x])) if any(v) else None,
                            "offsets": [x[2] if x else None for x in v]} for n, v in per.items()}
    with open("results/pilot_stage1_summary.json", "w") as f:
        json.dump(s, f, indent=1)
    plot(runs)
    return s


def plot(runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=130)
    for a, r in runs.items():
        st = np.array([x["step"] for x in r["log"]])
        lo = np.array([x["loss"] for x in r["log"]])
        ax.plot(st, lo, color=COLORS[a], lw=1, alpha=0.3)
        k = 8
        mm = np.convolve(lo, np.ones(k) / k, mode="valid")
        ax.plot(st[k - 1:], mm, color=COLORS[a], lw=2, label=LABELS[a] + f", {k}-step mean")
        ax.annotate(a, (st[-1], mm[-1]), xytext=(4, 0), textcoords="offset points", color="#191919", va="center")
    ax.set_xlabel("optimizer step (batch 8 clips of 12 latents)")
    ax.set_ylabel("train x0 MSE (random level per chunk)")
    ax.set_title("Pilot 1 training loss, same data order and seed", loc="left", color="#191919")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("figures/pilot_stage1_loss.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(10, 3.4), dpi=130)
    for ax, lv in zip(axs, LEVELS):
        for j, (a, r) in enumerate(runs.items()):
            y0 = r["held_out"]["step0"]["summary"]["infer_like_mean"][lv]
            y1 = r["held_out"]["final"]["summary"]["infer_like_mean"][lv]
            ax.plot([0, 1], [y0, y1], color=COLORS[a], lw=2, marker="o", ms=8, mec="white", mew=2,
                    label=LABELS[a] if lv == LEVELS[0] else None)
        ax.set_xticks([0, 1], ["step 0", f"step {runs['student']['steps_done']}/{runs['control']['steps_done']}"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"t = {lv}", color="#191919")
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("held-out x0 MSE (24 clips)")
    fig.suptitle("Held-out loss at inference conditions (past chunks cached at t = 255)", x=0.01, ha="left",
                 color="#191919")
    fig.legend(frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig("figures/pilot_stage1_heldout.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    s = main(sys.argv[1] if len(sys.argv) > 1 else None)
    assert set(s["arms"]) == {"control", "student"}
    assert all(np.isfinite(v) for v in s["student_over_control"]["final"].values())
    print(json.dumps({k: s[k] for k in ("student_over_control", "gap_closed_fraction")}, indent=1))
    print("ok")
