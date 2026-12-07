"""README figures, built only from results/*.json. Light and dark variants of each.

  figures/arch_{light,dark}.svg        the served pipeline on one H100, with per-stage times from one app call
  figures/speed_{light,dark}.png       compute time per second of video, by GPU and configuration
  figures/lag_{light,dark}.png         how late the face is behind its voice at the server, per app configuration
  figures/steps_{light,dark}.png       2 vs 4 denoising steps in the served configuration, in units of the seed floor
  figures/transport_{light,dark}.png   JPEG vs H.264 face video: bitrate vs SSIM, and voice lag on a 600 kbit/s link

The L40S ladder (figures/ladder_*.png) and the older quality and latency figures come from scripts/make_figures.py.
Palette: the validated categorical slots used by scripts/make_figures.py (dataviz skill palette, light and dark).
Usage: nice -n 10 .venv/bin/python scripts/make_readme_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6", "band": "#ececec",
              "s": ["#257de0", "#f47230", "#00b894"], "box": "#f6f8fa", "edge": "#c9d1d9"},
    "dark": {"bg": "#0d1117", "text": "#e6edf3", "muted": "#9198a1", "grid": "#30363d", "band": "#262c34",
             "s": ["#338ced", "#e76624", "#00a888"], "box": "#161b22", "edge": "#3d444d"},
}
DPI = 160
SOURCES = {}  # figure -> result files it reads (checked in __main__)


def load(name, fig=None):
    if fig:
        SOURCES.setdefault(fig, set()).add(name)
    with open(f"results/{name}.json") as f:
        return json.load(f)


def style(ax, t, grid_axis="x"):
    ax.set_facecolor(t["bg"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9)
    ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- speed: compute per second of video, by GPU
def speed_rows():
    rows = []
    l4 = load("aura_l4_eager_asreleased", "speed")
    assert l4["status"] == "oom"
    rows.append(("L4", "as released", None, "out of memory while loading", "aura_l4_eager_asreleased"))
    for gpu, label, name, chunk_s in (
        ("L4", "compile + VAE fixes, 4 steps", "aura_l4_c_vaefuse_cl", 1.0),
        ("L40S", "as released", "aura_l40s_eager_asreleased", 1.0),
        ("L40S", "all changes + SageAttention2, 4 steps", "aura_l40s_sg_b1_sage", 1.0),
        ("L40S", "all changes + SageAttention2, 2 steps", "aura_l40s_sg_b2_steps2", 1.0),
    ):
        d = load(name, "speed")
        assert d["resolution"] == {"width": 576, "height": 576}
        p50 = d["summary"]["chunk_wall_ms_steady"]["p50"]
        rows.append((gpu, label, p50 / (chunk_s * 1000), f"{p50:,.0f} ms per 1 s chunk", name))
    for label, name in (("no Sage, 4 steps, 0.5 s chunks", "engine_h100_nosage_s4_fpb2w2"),
                        ("no Sage, 2 steps, 0.5 s chunks", "engine_h100_nosage_s2_fpb2w2")):
        d = load(name, "speed")
        gpu = d["metadata"]["gpu"]
        gpu = "H200" if "H200" in gpu else "H100"
        assert d["chunk_seconds_of_video"] == 0.5
        p50 = d["summary"]["chunk_interval_ms_steady"]["p50"]
        rows.append((gpu, label, p50 / 500.0, f"{p50:,.1f} ms per 0.5 s chunk", name))
    return rows


def speed(theme):
    t = THEMES[theme]
    rows = speed_rows()
    color = {"L4": t["s"][2], "L40S": t["s"][0], "H100": t["s"][1], "H200": t["s"][1]}
    fig, ax = plt.subplots(figsize=(9, 4.0), facecolor=t["bg"])
    style(ax, t)
    y = list(range(len(rows)))[::-1]
    for yi, (gpu, label, rtf, note, _) in zip(y, rows):
        if rtf is None:
            ax.text(1.1, yi, note, va="center", fontsize=9, color=t["muted"], style="italic")
            continue
        ax.barh(yi, rtf, height=0.62, color=color[gpu], edgecolor=t["bg"], linewidth=2)
        ax.text(max(rtf, 1.0) + 0.06, yi, f"{rtf:.2f}x   ({note})", va="center", fontsize=8.5, color=t["text"])
    ax.set_yticks(y, [f"{r[0]} · {r[1]}" for r in rows], color=t["text"], fontsize=9)
    ax.axvline(1.0, color=t["text"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(1.03, -0.55, "real time", fontsize=8.5, color=t["muted"], va="bottom")
    ax.set_xlim(0, 7.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("compute time per second of video (steady chunk p50 / chunk length) · 576x576 · 16 fps",
                  color=t["muted"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (t["s"][2], t["s"][0], t["s"][1])]
    ax.legend(handles, ["L4 (24 GB)", "L40S (48 GB)", "H100 / H200 (80 / 141 GB)"], loc="lower right",
              frameon=False, fontsize=8.5, labelcolor=t["text"])
    ax.set_title("AURA-1.3B face only: time to make one second of video", loc="left", color=t["text"],
                 fontsize=12, pad=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- lag: server-side face lag per app configuration
def lag_rows():
    out = []
    cfgs = (
        ("2x L40S · 1 s chunks · 2 steps", "app_smoke_20261128", 1.0),
        ("3x L40S · 0.5 s chunks · 4 steps", "app_smoke_20261128_1722_fpb2w2", 0.5),
        ("1x H100 · 0.5 s chunks · 4 steps", "ab_20261202_0026_F1", 0.5),
        ("1x H100 · 0.5 s chunks · 2 steps", "chrome_s2_20261202_0119_H1", 0.5),
    )
    for label, name, chunk_s in cfgs:
        d = load(name, "lag")
        face = d["face"]
        f_meta = d["server_ready"]["face"]
        assert f_meta["fps"] == 16
        cs = f_meta.get("chunk_s", 1.0)
        assert abs(cs - chunk_s) < 1e-9, (name, cs)
        D = face["server_D_s_steady"]
        out.append((label, chunk_s, D["p50"], D["max"], f_meta["gpu"], name))
    return out


def lag(theme):
    t = THEMES[theme]
    rows = lag_rows()
    h1 = load("chrome_s2_20261202_0119_H1", "lag")
    ws1 = load("chrome_s2_20261202_0119_chrome_ws1", "lag")
    need_p95 = h1["face"]["delay_needed_s_client"]["p95"]
    hold = ws1["final_delay_s"]
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor=t["bg"])
    style(ax, t)
    y = list(range(len(rows)))[::-1]
    for yi, (label, chunk_s, p50, mx, gpu, _) in zip(y, rows):
        ax.barh(yi, chunk_s, height=0.56, color=t["s"][1], edgecolor=t["bg"], linewidth=2)
        ax.barh(yi, p50 - chunk_s, left=chunk_s, height=0.56, color=t["s"][0], edgecolor=t["bg"], linewidth=2)
        ax.plot([p50, mx], [yi, yi], color=t["muted"], linewidth=1.2)
        ax.plot([mx], [yi], "|", color=t["muted"], markersize=9)
        ax.text(mx + 0.04, yi, f"p50 {p50:.2f} s (max {mx:.2f})", va="center", fontsize=8.5, color=t["text"])
    # browser-side markers on the last row (same call family, one H100, 2 steps)
    yl = y[-1]
    for x, txt, dy in ((need_p95, f"browser needed (p95): {need_p95:.2f} s", -0.42),
                       (hold, f"page hold at call end: {hold:.2f} s", 0.42)):
        ax.plot([x], [yl + dy * 0.55], marker="v" if dy > 0 else "^", color=t["text"], markersize=6)
        ax.text(x + 0.04, yl + dy * 0.55, txt, va="center", fontsize=8, color=t["muted"])
    ax.set_yticks(y, [r[0] for r in rows], color=t["text"], fontsize=9)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-0.85, len(rows) - 0.4)
    ax.set_xlabel("seconds from the start of a chunk's audio to its frames being ready on the server (D, steady chunks)",
                  color=t["muted"], fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (t["s"][1], t["s"][0])]
    ax.legend(handles, ["waiting for the chunk's own audio", "render, decode, encode, queueing"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=8.5,
              labelcolor=t["text"])
    ax.set_title("How far the face runs behind its voice (live app, server side)", loc="left", color=t["text"],
                 fontsize=12, pad=24)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- steps: 2 vs 4 in the served config
STEP_METRICS = (
    ("sharpness", "sharpness proxy", "higher = sharper"),
    ("lse_c", "SyncNet LSE-C", "higher = better sync"),
    ("lse_d", "SyncNet LSE-D", "lower = better sync"),
    ("frame_diff_centre", "motion (frame change)", "lower = calmer face"),
    ("jitter_centre", "jitter (2nd difference)", "lower = calmer face"),
    ("seam_ratio", "chunk seam ratio", "1 = no visible seam"),
)


def steps(theme):
    t = THEMES[theme]
    q = load("quality_l40s_fpb2w2_steps2_summary", "steps")
    assert q["n_clips"] == 12 and q["served_configuration"]["sage"] is False
    pm = q["per_metric"]
    fig, ax = plt.subplots(figsize=(9, 3.9), facecolor=t["bg"])
    style(ax, t)
    n = len(STEP_METRICS)
    ax.axvspan(-1, 1, color=t["band"], linewidth=0, zorder=0)
    ax.axvline(0, color=t["muted"], linewidth=1)
    for i, (k, name, hint) in enumerate(STEP_METRICS):
        yi = n - 1 - i
        m = pm[k]
        fl = m["seed_floor_s4_mean_abs"]
        d = m["paired_delta_s2_minus_s4"]
        lo, hi = d["ci95"]
        ax.plot([lo / fl, hi / fl], [yi, yi], color=t["s"][0], linewidth=2.2, solid_capstyle="round")
        ax.plot([d["mean"] / fl], [yi], "o", color=t["s"][0], markersize=8, markeredgecolor=t["bg"],
                markeredgewidth=2)
        ax.text(2.55, yi, f"{m['s4_mean']:.2f} → {m['s2_mean']:.2f}   Δ {d['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                va="center", fontsize=8.2, color=t["text"])
        ax.text(2.55, yi - 0.32, f"seed floor ±{fl:.2f} · {hint}", va="center", fontsize=7.4, color=t["muted"])
    ax.set_yticks(range(n), [m[1] for m in STEP_METRICS][::-1], color=t["text"], fontsize=9)
    ax.set_xlim(-4.0, 6.0)
    ax.set_xticks([-4, -3, -2, -1, 0, 1, 2])
    ax.set_ylim(-0.7, n - 0.4)
    ax.set_xlabel("paired change, 2 steps minus 4 steps, in units of the seed floor (95% CI; shaded: ±1 floor)",
                  color=t["muted"], fontsize=8.5)
    ax.text(2.55, n - 0.45, "4 steps → 2 steps, raw units", fontsize=8.2, color=t["muted"], va="bottom")
    ax.set_title("What 2 denoising steps cost (12 paired clips, 0.5 s chunks, L40S)", loc="left",
                 color=t["text"], fontsize=12, pad=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- transport: JPEG vs H.264
def transport(theme):
    t = THEMES[theme]
    cb = load("codec_bitrate_384", "transport")["results"]
    ab = {r["call"]: r for r in load("ab_20261202_0026_summary", "transport")["rows"]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), facecolor=t["bg"], gridspec_kw={"width_ratios": [1.1, 1]})
    style(a, t, "both")
    jp = sorted((v["kbit_s"], v["ssim"], k.split("_q")[1]) for k, v in cb.items() if k.startswith("jpeg_q"))
    a.plot([p[0] for p in jp], [p[1] for p in jp], "o-", color=t["s"][1], linewidth=2, markersize=7,
           markeredgecolor=t["bg"], markeredgewidth=1.5, label="JPEG (q40 / q55 / q65)")
    for name, key, c in (("H.264 x264 zerolatency", "h264_x264_zerolatency", t["s"][0]),
                         ("VP8 realtime", "vp8_realtime", t["s"][2])):
        pts = cb[key]
        a.plot([p["kbit_s"] for p in pts], [p["ssim"] for p in pts], "o-", color=c, linewidth=2, markersize=7,
               markeredgecolor=t["bg"], markeredgewidth=1.5, label=name)
    a.set_xlabel("bitrate (kbit/s), 384x384 at 16 fps", color=t["muted"], fontsize=8.5)
    a.set_ylabel("SSIM vs source frames", color=t["muted"], fontsize=8.5)
    a.set_xlim(0, 1700)
    a.legend(frameon=False, fontsize=8, labelcolor=t["text"], loc="lower right")
    a.set_title("Bits for the same picture", loc="left", color=t["text"], fontsize=10)

    style(b, t)
    js, hs = ab["J_slow"], ab["H_slow"]
    rows = (("voice lag p95", js["voice_lag_p95_s"], hs["voice_lag_p95_s"]),
            ("voice lag max", js["voice_lag_max_s"], hs["voice_lag_max_s"]))
    y = [1, 0]
    for yi, (label, jv, hv) in zip(y, rows):
        b.barh(yi + 0.18, jv, height=0.34, color=t["s"][1], edgecolor=t["bg"], linewidth=2)
        b.barh(yi - 0.18, hv, height=0.34, color=t["s"][0], edgecolor=t["bg"], linewidth=2)
        b.text(jv + 0.08, yi + 0.18, f"{jv:.2f} s", va="center", fontsize=8.5, color=t["text"])
        b.text(hv + 0.08, yi - 0.18, f"{hv:.2f} s", va="center", fontsize=8.5, color=t["text"])
    b.set_yticks(y, [r[0] for r in rows], color=t["text"], fontsize=9)
    b.set_xlim(0, 6.6)
    b.set_xlabel("seconds, one call each, link limited to 600 kbit/s", color=t["muted"], fontsize=8.5)
    nf = js["frames"] + js["frames_dropped"]
    b.text(6.5, -0.62, f"face frames dropped: JPEG {js['frames_dropped']} of {nf}, "
           f"H.264 {hs['frames_dropped']} of {hs['frames'] + hs['frames_dropped']}",
           ha="right", fontsize=7.8, color=t["muted"])
    b.set_ylim(-0.8, 2.1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (t["s"][1], t["s"][0])]
    b.legend(handles, [f"JPEG ({js['kbit_s']:.0f} kbit/s sent)", f"H.264 ({hs['kbit_s']:.0f} kbit/s)"],
             frameon=False, fontsize=8, labelcolor=t["text"], loc="upper right")
    b.set_title("Voice on a slow link", loc="left", color=t["text"], fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- architecture (SVG, hand-laid)
def arch_svg(theme):
    t = THEMES[theme]
    h1 = load("chrome_s2_20261202_0119_H1", "arch")
    face = h1["face"]
    moshi = h1["moshi"]
    meta = h1["server_ready"]["face"]
    assert meta["gpu"].startswith("NVIDIA H100") and meta["steps"] == [1000, 255] and meta["chunk_s"] == 0.5
    assert h1["video_codec"] == "h264" and h1["voice_codec"] == "opus"
    mos = f"{moshi['frame_ms']['p50']:.1f} ms p50, {moshi['frame_ms']['p99']:.1f} ms p99 per frame"
    den = f"{face['server_denoise_ms_steady']['p50']:.0f} ms per 0.5 s chunk"
    dec = f"{face['server_decode_ms_steady']['p50']:.0f} ms"
    enc = f"{face['server_jpeg_ms_steady']['p50']:.0f} ms per chunk"
    D = face["server_D_s_steady"]["p50"]
    W, H = 1200, 430
    voice, facec = t["s"][1], t["s"][0]
    font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{font}" role="img" aria-label="kao pipeline on one H100">',
           f'<rect width="{W}" height="{H}" rx="14" fill="{t["bg"]}"/>',
           '<defs>'
           f'<marker id="av" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0 0L10 5L0 10z" fill="{voice}"/></marker>'
           f'<marker id="af" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0 0L10 5L0 10z" fill="{facec}"/></marker>'
           f'<marker id="am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0 0L10 5L0 10z" fill="{t["muted"]}"/></marker>'
           '</defs>']

    def box(x, y, w, h, title, lines, accent, sub=None):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{t["box"]}" '
                   f'stroke="{t["edge"]}" stroke-width="1.2"/>')
        out.append(f'<rect x="{x}" y="{y + 10}" width="4" height="{h - 20}" rx="2" fill="{accent}"/>')
        out.append(f'<text x="{x + 16}" y="{y + 26}" font-size="16.5" font-weight="600" fill="{t["text"]}">'
                   f'{title}</text>')
        for i, ln in enumerate(lines):
            out.append(f'<text x="{x + 16}" y="{y + 49 + i * 19}" font-size="13.5" fill="{t["muted"]}">{ln}</text>')
        if sub:
            out.append(f'<text x="{x + w / 2}" y="{y + h + 19}" font-size="13.5" text-anchor="middle" '
                       f'fill="{t["text"]}">{sub}</text>')

    def arrow(x1, y1, x2, y2, c, m, label=None, lx=None, ly=None, dash=False):
        d = ' stroke-dasharray="5 4"' if dash else ""
        out.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{c}" stroke-width="2" fill="none"{d} '
                   f'marker-end="url(#{m})"/>')
        if label:
            out.append(f'<text x="{lx if lx is not None else (x1 + x2) / 2}" y="{ly if ly is not None else y1 - 8}" '
                       f'font-size="12.5" text-anchor="middle" fill="{t["muted"]}">{label}</text>')

    # GPU frame
    out.append(f'<rect x="215" y="22" width="765" height="356" rx="14" fill="none" stroke="{t["edge"]}" '
               f'stroke-width="1.4" stroke-dasharray="7 5"/>')
    out.append(f'<text x="231" y="44" font-size="13.5" font-weight="600" fill="{t["muted"]}">'
               f'one NVIDIA H100 80GB (Modal) · voice and face share the GPU</text>')
    # browser columns
    box(20, 70, 170, 96, "Browser: mic", ["caller's voice", "Opus, 80 ms packets"], voice)
    box(1000, 70, 180, 96, "Browser: speaker", ["Moshi's voice, held", f"by the delay D"], voice)
    box(1000, 222, 180, 116, "Browser: face", ["WebCodecs decode", "frame k shown at", "voice clock + k/16 s"],
        facec)
    # voice lane
    box(260, 62, 300, 112, "Moshi 7B (Kyutai)", ["full-duplex speech model, bf16", "listens and speaks every 80 ms",
                                                 mos], voice)
    arrow(190, 118, 258, 118, voice, "av", "websocket", ly=110)
    arrow(560, 104, 998, 104, voice, "av", "voice, Opus", ly=96)
    # tokens down
    arrow(336, 174, 336, 220, t["muted"], "am", None, dash=True)
    out.append(f'<text x="346" y="202" font-size="12.5" fill="{t["muted"]}">codebook-0 audio tokens, 12.5 Hz '
               f'(no Mimi re-encode)</text>')
    # face lane
    box(236, 222, 200, 116, "Audio features", ["mimi.decode_latent", "causal 12.5 → 25 Hz", "resampler"], facec)
    box(454, 222, 232, 116, "AURA-1.3B DiT", ["Wan2.1-based, Kyutai's weights", "2 steps (1000, 255), KV cache",
                                               "0.5 s chunk = 8 frames"], facec, sub=den)
    box(704, 222, 256, 116, "Wan2.1 VAE decode", ["fused norm + SiLU, channels-last", "576x576 at 16 fps",
                                                   "then H.264 at 384 px"], facec, sub=f"{dec}, x264 {enc}")
    arrow(436, 280, 452, 280, facec, "af")
    arrow(686, 280, 702, 280, facec, "af")
    arrow(960, 280, 998, 280, facec, "af")
    out.append(f'<text x="600" y="412" font-size="13" text-anchor="middle" fill="{t["muted"]}">'
               f'Face frames are ready D = {D:.2f} s (p50) after their audio starts: 0.5 s of chunk audio plus '
               f'render. Times from results/chrome_s2_20261202_0119_H1.json.</text>')
    out.append('</svg>')
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    made = []
    for theme in THEMES:
        for name, fn in (("speed", speed), ("lag", lag), ("steps", steps), ("transport", transport)):
            fig = fn(theme)
            path = f"figures/{name}_{theme}.png"
            fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
            plt.close(fig)
            made.append(path)
        path = f"figures/arch_{theme}.svg"
        with open(path, "w") as f:
            f.write(arch_svg(theme))
        made.append(path)
    # self-checks: files exist and are small; numbers quoted in README match the JSONs
    assert all(2_000 < os.path.getsize(p) < 400_000 for p in made), [(p, os.path.getsize(p)) for p in made]
    r = {row[4]: row for row in speed_rows()}
    assert round(r["aura_l40s_eager_asreleased"][2], 3) == 3.253
    assert round(r["aura_l40s_sg_b2_steps2"][2], 3) == 0.918
    assert r["engine_h100_nosage_s2_fpb2w2"][0] == "H200"  # Modal served an H200 for this "H100" run
    lr = {row[5]: row for row in lag_rows()}
    assert round(lr["chrome_s2_20261202_0119_H1"][2], 3) == 0.767
    assert round(lr["app_smoke_20261128"][2], 3) == 2.133
    for fig_name, files in sorted(SOURCES.items()):
        print(fig_name, "<-", ", ".join(f"results/{f}.json" for f in sorted(files)))
    print("\n".join(made))
    print("ok")
