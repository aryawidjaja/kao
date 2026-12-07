"""Summarize one JPEG-vs-H.264 A/B run of scripts/h264_ab.sh into one table and one JSON (no network, no model).

    .venv/bin/python scripts/h264_ab_summary.py results/h264ab_<stamp>     # reads results/h264ab_<stamp>_*.json

Per call: voice lateness at the client (arrival of agent audio frame i minus (frame 0 + i x 80 ms)), the playback
delay each face frame needed, face frames received / dropped, video kbit/s, server encode ms per chunk (JPEG or
x264), server D, network RTT; for Chrome also the page's late face frames, decode time and audio underruns.
"""
import json
import sys
from pathlib import Path


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def row_tc(name, d):
    f = d["face"]
    enc = [c.get("jpeg_ms") for c in f["chunks"] if c.get("jpeg_ms") is not None]
    enc.sort()
    return {"call": name, "client": "test_client" + (" 600k" if d.get("down_kbps_emulated") else ""),
            "video": d.get("video_codec"), "voice_lag_p95_s": g(d, "voice_lag_s", "p95"),
            "voice_lag_max_s": g(d, "voice_lag_s", "max"), "need_p50_s": g(f, "delay_needed_s_client", "p50"),
            "need_p95_s": g(f, "delay_needed_s_client", "p95"), "need_max_s": g(f, "delay_needed_s_client", "max"),
            "frames": f["frames_received"], "frames_dropped": f["frames_dropped"], "kbit_s": d.get("video_kbit_s"),
            "encode_ms_p50": enc[len(enc) // 2] if enc else None, "encode_ms_max": enc[-1] if enc else None,
            "server_D_p50_s": g(f, "server_D_s_steady", "p50"), "server_D_max_s": g(f, "server_D_s_steady", "max"),
            "rtt_p50_ms": g(d, "rtt_ms", "p50"), "rtt_max_ms": g(d, "rtt_ms", "max"),
            "levels": [v.get("level") for v in d.get("video_levels", [])], "bad_frames": f["bad_jpeg"], "flow": d.get("flow"),
            "face_ok": all((c.get("nan") in (0, None)) and (c.get("px_std") is None or c["px_std"] > 30) for c in f["chunks"]),
            "drop_reasons": __import__("collections").Counter(",".join(x.get("why", [])) for x in f.get("dropped_detail", [])).most_common(3)}


def row_chrome(name, d):
    return {"call": name, "client": "chrome", "video": d.get("video_codec"), "face_frames": d.get("face_frames"),
            "face_late": d.get("face_late_frames"), "need_p50_s": g(d, "delay_needed_s", "p50"),
            "need_p95_s": g(d, "delay_needed_s", "p95"), "need_max_s": g(d, "delay_needed_s", "max"),
            "final_delay_s": d.get("final_delay_s"), "decode_ms_p50": g(d, "face_decode_ms", "p50"),
            "decode_ms_p99": g(d, "face_decode_ms", "p99"), "decode_errors": d.get("face_decode_errors"),
            "undecodable": d.get("face_frames_undecodable"), "kbit_s": d.get("face_kbit_s"),
            "underrun_s": round(d["audio_underrun_samples"] / 24000, 3) if d.get("audio_underrun_samples") is not None else None,
            "moshi_late": d.get("moshi_late_frames"), "rtt_p50_ms": g(d, "rtt_ms", "p50"), "rtt_max_ms": g(d, "rtt_ms", "max"),
            "server_D_max_s": g(d, "server_D_s", "max")}


if __name__ == "__main__":
    pre = sys.argv[1]
    rows = []
    names = ("F1", "A1", "F2", "A2", "F3", "A3", "F_slow", "A_slow", "chrome_H") if "flowab" in pre else \
        ("J1", "H1", "J2", "H2", "F1", "A1", "F2", "A2", "J_slow", "H_slow", "chrome_H", "chrome_J") if "/ab_" in pre else \
        ("J1", "H1", "J2", "H2", "J_slow", "H_slow", "chrome_H", "chrome_J")
    for name in names:
        p = Path(f"{pre}_{name}.json")
        if not p.exists():
            rows.append({"call": name, "missing": True})
            continue
        d = json.loads(p.read_text())
        rows.append(row_chrome(name, d) if name.startswith("chrome") else row_tc(name, d))
    for r in rows:
        print(json.dumps(r))
    Path(f"{pre}_summary.json").write_text(json.dumps({"rows": rows, "source": f"{pre}_*.json",
                                                       "made_by": "scripts/h264_ab_summary.py"}, indent=1))
    assert any(not r.get("missing") for r in rows), "no results found"
    print("wrote", f"{pre}_summary.json")
