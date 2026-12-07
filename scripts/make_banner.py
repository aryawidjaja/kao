"""README banner and logo for kao, light and dark (assets/banner-{light,dark}.svg, assets/logo-{light,dark}.svg),
plus the web app's copies (app/web/logo.svg, app/web/logo-dark.svg).

The logo is the 🙂 emoji on a rounded tile (drawn with the viewer's emoji font). On the right of the banner, voice
bars turn into video frames whose mouths open with the sound; below, the headline numbers from the README.
Usage: .venv/bin/python scripts/make_banner.py
"""

import os

T = {
    "light": dict(bg0="#f1f4f8", bg1="#e3e8ef", tile0="#ffffff", tile1="#dfe5ee", rim0="#ffffff", rim1="#c9d2df",
                  st0="#5aa0f2", st1="#1f5fbf", dot0="#7be3b9", dot1="#1baf7a", dot2="#0d7a53", shadow="#a9b6c8",
                  shadow_op="0.55", title="#1d2430", sub="#5b6473", bar="#ff7a3d", frame="#ffffff",
                  frame_edge="#c9d2df", rule="#1d2430"),
    "dark": dict(bg0="#20242b", bg1="#15171c", tile0="#2a2f38", tile1="#16191f", rim0="#3a404b", rim1="#0c0e12",
                 st0="#6db0ff", st1="#2a78d6", dot0="#8ff0c8", dot1="#1fc48a", dot2="#0e7d56", shadow="#000000",
                 shadow_op="0.45", title="#e9edf3", sub="#a3abb9", bar="#ff7a3d", frame="#232830",
                 frame_edge="#3a404b", rule="#e9edf3"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Helvetica, Arial, sans-serif"
EMOJI_FONT = "'Apple Color Emoji', 'Segoe UI Emoji', 'Noto Color Emoji', sans-serif"
# headline numbers, as in README "In short" (sources linked there)
STATS = [("3.5×", "faster face"), ("2.3×", "less GPU memory"), ("2.8×", "less voice-to-face lag"),
         ("1 GPU", "for voice and face")]


def defs(c):
    return (
        "<defs>"
        f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["bg0"]}"/>'
        f'<stop offset="1" stop-color="{c["bg1"]}"/></linearGradient>'
        f'<linearGradient id="tile" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["tile0"]}"/>'
        f'<stop offset="1" stop-color="{c["tile1"]}"/></linearGradient>'
        f'<linearGradient id="rim" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["rim0"]}"/>'
        f'<stop offset="1" stop-color="{c["rim1"]}"/></linearGradient>'
        f'<linearGradient id="stroke" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{c["st0"]}"/>'
        f'<stop offset="1" stop-color="{c["st1"]}"/></linearGradient>'
        f'<radialGradient id="dot" cx="0.35" cy="0.3" r="0.75"><stop offset="0" stop-color="{c["dot0"]}"/>'
        f'<stop offset="0.55" stop-color="{c["dot1"]}"/><stop offset="1" stop-color="{c["dot2"]}"/></radialGradient>'
        "</defs>"
    )


def tile(c):
    return ('<rect x="4" y="4" width="248" height="248" rx="58" fill="url(#rim)"/>'
            '<rect x="12" y="12" width="232" height="232" rx="52" fill="url(#tile)"/>'
            f'<text x="128" y="132" text-anchor="middle" dominant-baseline="central" font-family="{EMOJI_FONT}" '
            'font-size="150">🙂</text>')


def banner(theme):
    c = T[theme]
    bars = [44, 92, 132, 72, 160, 104, 56, 120]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="400" viewBox="0 0 1280 400" role="img" '
           f'aria-label="kao: a real-time face for a full-duplex voice">', defs(c),
           '<rect width="1280" height="400" fill="url(#bg)"/>']
    # voice bars
    out.append(f'<g fill="{c["bar"]}" opacity="0.9">')
    for i, h in enumerate(bars):
        x = 806 + i * 18
        out.append(f'<rect x="{x}" y="{150 - h / 2}" width="9" height="{h}" rx="4.5"/>')
    out.append("</g>")
    out.append(f'<path d="M962 150H1000" stroke="{c["rule"]}" stroke-width="2" stroke-dasharray="6 5" '
               f'opacity="0.35"/>')
    # frames: mouths open with the bars (every other bar)
    for i, h in enumerate((bars[0], bars[4], bars[6], bars[2])):
        x, y, w = 1012 + i * 62, 122, 54
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" rx="10" fill="{c["frame"]}" '
                   f'stroke="{c["frame_edge"]}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{x + 18}" cy="{y + 20}" r="4" fill="url(#dot)"/>')
        out.append(f'<circle cx="{x + 36}" cy="{y + 20}" r="4" fill="url(#dot)"/>')
        ry = 1.0 + h / 14
        out.append(f'<ellipse cx="{x + 27}" cy="{y + 37}" rx="10" ry="{ry:.1f}" fill="url(#stroke)"/>')
    out.append(f'<svg x="80" y="82" width="136" height="136" viewBox="0 0 256 256">{tile(c)}</svg>')
    out.append(f'<text x="246" y="152" font-family="{FONT}" font-size="66" font-weight="700" letter-spacing="-1.5" '
               f'fill="{c["title"]}">kao</text>')
    out.append(f'<text x="372" y="152" font-family="{FONT}" font-size="34" fill="{c["sub"]}">顔</text>')
    out.append(f'<text x="248" y="194" font-family="{FONT}" font-size="23" fill="{c["sub"]}">'
               f'A real-time face for a full-duplex voice</text>')
    out.append(f'<path d="M80 290H1200" stroke="{c["frame_edge"]}" stroke-width="1.5"/>')
    for i, (n, label) in enumerate(STATS):
        x = 80 + i * 285
        out.append(f'<text x="{x}" y="346" font-family="{FONT}" font-size="44" font-weight="700" letter-spacing="-1" '
                   f'fill="{c["st1"] if theme == "light" else c["st0"]}">{n}</text>')
        out.append(f'<text x="{x}" y="376" font-family="{FONT}" font-size="20" fill="{c["sub"]}">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)


def logo(theme):
    c = T[theme]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256" role="img" '
            f'aria-label="kao">{defs(c)}{tile(c)}</svg>\n')


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    made = []
    for theme in T:
        for name, fn in (("banner", banner), ("logo", logo)):
            p = f"assets/{name}-{theme}.svg"
            with open(p, "w") as f:
                f.write(fn(theme))
            made.append(p)
        p = "app/web/logo.svg" if theme == "light" else "app/web/logo-dark.svg"
        with open(p, "w") as f:
            f.write(logo(theme))
        made.append(p)
    assert all(os.path.getsize(p) > 500 for p in made)
    print("\n".join(made))
    print("ok")
