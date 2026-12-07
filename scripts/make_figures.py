"""Figures for the README / report, built only from results/*.json. Light and dark variants.

  figures/ladder_{light,dark}.png    L40S steady chunk time per configuration, split DiT / VAE decode / other,
                                     with the 1000 ms real-time line (one chunk = 1 s of 16 fps video)
  figures/quality_{light,dark}.png   paired change vs the released model (12 clips, 95% bootstrap CI):
                                     SyncNet LSE-C (left) and the sharpness proxy (right); two panels, one axis each
  figures/latency_{light,dark}.png   paced latency structure: 1 s of chunk audio + audio-complete -> frames-on-CPU

Palette: validated with the dataviz skill's validate_palette.js (light: blue/orange/aqua pass, contrast WARN ->
segments carry direct labels and a legend; dark: all pass).
Usage: nice -n 10 .venv/bin/python scripts/make_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "s": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"bg": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#383838",
             "s": ["#338ced", "#e76624", "#00a888"]},
}

LADDER = [
    ("As released (eager)", "aura_l40s_eager_asreleased"),
    ("+ bf16 weights, T5 pre-encode, compile", "aura_l40s_b0_compile"),
    ("+ VAE: dtype-preserving fused norm", "aura_l40s_c_vaefuse"),
    ("+ VAE: channels-last", "aura_l40s_c_vaefuse_cl"),
    ("+ SageAttention2 (8-bit)", "aura_l40s_sg_b1_sage"),
    ("3 denoising steps", "aura_l40s_sg_b2_steps3"),
    ("2 denoising steps", "aura_l40s_sg_b2_steps2"),
]


def load(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


def style(ax, t):
    ax.set_facecolor(t["bg"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def ladder(theme):
    t = THEMES[theme]
    rows = []
    for label, name in LADDER:
        s = load(name)["summary"]
        chunk = s["chunk_wall_ms_steady"]["p50"]
        dit = s["dit_gpu_ms_per_chunk_steady"]["p50"]
        vae = s["stage_gpu_ms_steady"]["vae_decode"]["p50"]
        rows.append((label, dit, vae, max(0.0, chunk - dit - vae), chunk))
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=t["bg"])
    style(ax, t)
    y = list(range(len(rows)))[::-1]
    for yi, (label, dit, vae, other, chunk) in zip(y, rows):
        left = 0.0
        for val, color, name in ((dit, t["s"][0], "DiT"), (vae, t["s"][1], "VAE decode"), (other, t["s"][2], "other")):
            ax.barh(yi, val, left=left, height=0.62, color=color, edgecolor=t["bg"], linewidth=2)
            left += val
        ax.text(max(chunk, 1000) + 40, yi, f"{chunk:,.0f} ms", va="center", fontsize=9, color=t["text"])
    ax.set_yticks(y, [r[0] for r in rows], color=t["text"], fontsize=9)
    ax.axvline(1000, color=t["text"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(1010, -0.55, "real time: 1 s of video per chunk", fontsize=8.5, color=t["muted"], va="top")
    ax.set_xlim(0, 3700)
    ax.set_xlabel("steady time per 1 s chunk, p50 (ms) · L40S · 576x576 · 16 fps", color=t["muted"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t["s"]]
    ax.legend(handles, ["DiT (denoising)", "VAE decode", "other"], loc="lower right", frameon=False, fontsize=9,
              labelcolor=t["text"])
    first = rows[0]
    ax.text(first[1] / 2, y[0], "DiT", ha="center", va="center", fontsize=8, color="#ffffff")
    ax.text(first[1] + first[2] / 2, y[0], "VAE", ha="center", va="center", fontsize=8, color="#ffffff")
    ax.set_title("AURA-1.3B on one L40S: one change at a time", loc="left", color=t["text"], fontsize=12, pad=12)
    ax.set_ylim(-0.9, len(rows) - 0.4)
    fig.tight_layout()
    return fig


def quality(theme):
    t = THEMES[theme]
    q = load("quality_summary_v1")
    names = [("vae", "+ VAE fixes"), ("sage", "+ SageAttention2"), ("steps3", "3 steps"), ("steps2", "2 steps")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), facecolor=t["bg"], sharey=True)
    for ax, metric, title, floor_key in ((axes[0], "lse_c", "Lip-sync: change in SyncNet LSE-C", "lse_c"),
                                         (axes[1], "sharpness", "Sharpness proxy: change", "sharpness")):
        style(ax, t)
        for i, (k, label) in enumerate(names[::-1]):
            m = q["configs"][k][metric]
            lo, hi = m["paired_delta_vs_ref_ci95"]
            ax.plot([lo, hi], [i, i], color=t["s"][0], linewidth=2, solid_capstyle="round")
            ax.plot([m["paired_delta_vs_ref_mean"]], [i], "o", color=t["s"][0], markersize=8,
                    markeredgecolor=t["bg"], markeredgewidth=2)
        ax.axvline(0, color=t["muted"], linewidth=1)
        fl = q["seed_floor_ref"][floor_key]["mean_abs_seed_diff"]
        ax.axvspan(-fl, fl, color=t["grid"], alpha=0.6, linewidth=0)
        ax.set_yticks(range(len(names)), [n[1] for n in names[::-1]], color=t["text"], fontsize=9)
        ax.set_title(title, loc="left", color=t["text"], fontsize=10)
        ax.set_xlabel(f"paired Δ vs released (95% CI) · shaded: seed floor ±{fl:.2f}", color=t["muted"], fontsize=8)
    fig.suptitle("Quality vs the released model: 12 paired clips (3 faces x 2 voices x 2 seeds)", x=0.01, ha="left",
                 color=t["text"], fontsize=11)
    fig.tight_layout()
    return fig


def latency(theme):
    t = THEMES[theme]
    rows = [
        ("1x L40S, 2 steps (face only)", load("engine_l40s_serial_s2_paced")["summary"]["audio_to_frames_s_steady"]["p50"]),
        ("2x L40S, 4 steps (face only)", load("engine_l40sx2_2gpu_s4_paced")["summary"]["audio_to_frames_s_steady"]["p50"]),
        ("2x L40S, 4 steps + Moshi on GPU 1",
         load("colocate_l40sx2_s4")["face"]["summary"]["audio_to_frames_s_steady"]["p50"]),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.0), facecolor=t["bg"])
    style(ax, t)
    y = list(range(len(rows)))[::-1]
    for yi, (label, render) in zip(y, rows):
        ax.barh(yi, 1.0, height=0.55, color=t["s"][1], edgecolor=t["bg"], linewidth=2)
        ax.barh(yi, render, left=1.0, height=0.55, color=t["s"][0], edgecolor=t["bg"], linewidth=2)
        ax.text(1.0 + render + 0.03, yi, f"{1.0 + render:.2f} s", va="center", fontsize=9, color=t["text"])
    ax.set_yticks(y, [r[0] for r in rows], color=t["text"], fontsize=9)
    ax.set_xlim(0, 3.3)
    ax.set_xlabel("seconds from the first audio sample of a chunk to its frames on the CPU (paced, p50)",
                  color=t["muted"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (t["s"][1], t["s"][0])]
    ax.legend(handles, ["waiting for the chunk's 1 s of audio", "rendering (audio complete -> frames)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=t["text"])
    ax.set_title("Where the face's latency goes", loc="left", color=t["text"], fontsize=12, pad=26)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    made = []
    for theme in THEMES:
        for name, fn in (("ladder", ladder), ("quality", quality), ("latency", latency)):
            fig = fn(theme)
            path = f"figures/{name}_{theme}.png"
            fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
            plt.close(fig)
            made.append(path)
    assert all(os.path.getsize(p) > 10_000 for p in made), made
    print("\n".join(made))
    print("ok")
