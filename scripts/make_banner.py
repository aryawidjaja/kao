"""README banner and logo for kao, light and dark (assets/banner-{light,dark}.svg, assets/logo-{light,dark}.svg).

Motif: a face whose mouth is a sound wave (Moshi is the voice, kao is the face); on the right, voice bars turn
into video frames whose mouths open with the sound. Same tile, font and layout as moshi-rt's banner, original art.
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
MOUTH = "M58 168 Q74 140 90 168 T122 168 T154 168 T186 168 T198 160"  # a sound wave as the mouth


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
    out = [
        '<rect x="4" y="4" width="248" height="248" rx="58" fill="url(#rim)"/>',
        '<rect x="12" y="12" width="232" height="232" rx="52" fill="url(#tile)"/>',
    ]
    for cx in (92, 164):  # eyes
        out.append(f'<circle cx="{cx + 3}" cy="{100 + 4}" r="15" fill="{c["shadow"]}" fill-opacity="{c["shadow_op"]}"/>')
        out.append(f'<circle cx="{cx}" cy="100" r="15" fill="url(#dot)"/>')
        out.append(f'<circle cx="{cx - 4}" cy="95" r="4.5" fill="#ffffff" fill-opacity="0.6"/>')
    out.append(f'<path d="{MOUTH}" fill="none" stroke="{c["shadow"]}" stroke-opacity="{c["shadow_op"]}" '
               'stroke-width="20" stroke-linecap="round" stroke-linejoin="round" transform="translate(3 5)"/>')
    out.append(f'<path d="{MOUTH}" fill="none" stroke="url(#stroke)" stroke-width="18" stroke-linecap="round" '
               'stroke-linejoin="round"/>')
    return "".join(out)


def banner(theme):
    c = T[theme]
    bars = [44, 92, 132, 72, 160, 104, 56, 120]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="300" viewBox="0 0 1280 300" role="img" '
           f'aria-label="kao: a real-time face for a full-duplex voice">', defs(c),
           '<rect width="1280" height="300" fill="url(#bg)"/>']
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
    assert all(os.path.getsize(p) > 500 for p in made)
    print("\n".join(made))
    print("ok")
