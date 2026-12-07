"""F1 metrics on kao-val-100: the AURA paper's set (arXiv 2611.26540 Sec. 4.1) computed by kao with public code.

Two steps, both inside the kao-f1 metrics image (bench/modal_f1.py):
  feats <set>  per clip features for one set (real | a | b | c | d), cached in /work/f1/feats/<set>.npz
  score        distances to the real set and per-clip comparisons, with bootstrap CIs -> results/f1_scores.json

Inputs per id: generated clip /work/f1/gen/<set>/<id>.mp4 (16 fps, 157 frames); real Hallo3 clip resampled to 16 fps
(ffmpeg fps=16) and scaled to the generated size; reference = Hallo3 frame 0.

Metrics (choices the paper does not state are marked "kao choice"):
  FID   clean-fid "clean" mode (PIL bicubic 299, Inception torchscript), every 4th frame of each clip (kao choice).
  FVD   StyleGAN-V I3D torchscript, raw logits-layer features (return_features=True), generated 16-frame windows at
        @0, @101, @109 (paper) against a real reference of every non-overlapping 16-frame window of the real clips
        (kao choice: Hallo3 clips are 2-18.7 s, median 3.0 s); preprocessing as common_metrics_on_video_quality styleganv (short side 224 bilinear,
        centre crop, [-1, 1]). Mean of the three offsets = the paper's main-table number.
  JEDi  videojedi 1.1.0 (V-JEPA ViT-H/16 + SSv2 probe pooler, MMD poly kernel x 100), same windows, frames resized to
        224 short side and centre-cropped (kao choice; the package does not resize).
  CSIM  insightface buffalo_l ArcFace (largest face), cosine of reference-frame embedding vs every 4th frame, mean.
  WE    torchvision RAFT-large (C_T_SKHT_V2 weights), flow from frame t+1 to t, warp t+1 onto t, mean |residual| on
        [0, 1] RGB over all consecutive pairs, no occlusion mask (paper unspecified), frames at half size (cost).
  Sharp face-aligned Laplacian variance (A.9 spirit): every 3rd frame (~5 fps), largest face aligned to the ArcFace
        template at 256x256 (insightface norm_crop), grey inner face x 25-75 %, y 35-95 % (kao choice of box).
  Sync-C/D come from bench/syncnet_eval.py (same clips), merged in score.

    python bench/f1_metrics.py feats a
    python bench/f1_metrics.py score
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

F1 = "/work/f1"
SETS = ["real", "a", "b", "c", "d"]
OFFSETS = (0, 101, 109)
FRAMES = 157
I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"


def read_frames(path, size=None, fps=None, n=FRAMES):
    """-> uint8 [T, H, W, 3] via ffmpeg (optionally resampled to fps and scaled to size=(W, H))."""
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if size:
        vf.append(f"scale={size[0]}:{size[1]}:flags=bicubic")
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=width,height", "-of", "json", path], capture_output=True, text=True).stdout)
    w, h = size or (probe["streams"][0]["width"], probe["streams"][0]["height"])
    cmd = ["ffmpeg", "-v", "error", "-i", path] + (["-vf", ",".join(vf)] if vf else []) + \
          ["-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def centre224(x):
    """x float [N, C, T, H, W] in [0, 1] -> short side 224 bilinear, centre crop 224."""
    import torch.nn.functional as F
    n, c, t, h, w = x.shape
    s = 224 / min(h, w)
    th, tw = (224, int(np.ceil(w * s))) if h < w else (int(np.ceil(h * s)), 224)
    y = F.interpolate(x.transpose(1, 2).reshape(n * t, c, h, w), size=(th, tw), mode="bilinear", align_corners=False)
    y0, x0 = (th - 224) // 2, (tw - 224) // 2
    return y[:, :, y0:y0 + 224, x0:x0 + 224].reshape(n, t, c, 224, 224).transpose(1, 2)


class Models:
    def __init__(self, dev):
        import torch
        self.dev = dev
        from cleanfid.features import build_feature_extractor
        from cleanfid.resize import build_resizer
        self.incep = build_feature_extractor("clean", dev, use_dataparallel=False)
        self.resize = build_resizer("clean")
        os.makedirs(f"{F1}/models", exist_ok=True)
        i3d = f"{F1}/models/i3d_torchscript.pt"
        if not os.path.exists(i3d):
            subprocess.run(["wget", "-q", I3D_URL, "-O", i3d], check=True)
        self.i3d = torch.jit.load(i3d).eval().to(dev)
        from videojedi import VJEPA
        cwd = os.getcwd()
        os.chdir(f"{F1}/models")  # the package fetches its yaml/weights relative to model_dir / cwd
        self.vjepa = VJEPA(model_dir=f"{F1}/models")
        os.chdir(cwd)
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        from insightface.app import FaceAnalysis
        self.face = FaceAnalysis(name="buffalo_l", root=f"{F1}/models/insightface",
                                 providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                                 allowed_modules=["detection", "recognition"])
        self.face.prepare(ctx_id=0, det_size=(640, 640))
        self.ort_providers = self.face.models["detection"].session.get_providers()
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.raft_w = Raft_Large_Weights.C_T_SKHT_V2
        self.raft = raft_large(weights=self.raft_w).eval().to(dev)

    def biggest(self, rgb):
        faces = self.face.get(rgb[:, :, ::-1].copy())
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def clip_feats(m, fr, ref_rgb, real=False):
    import torch
    import torch.nn.functional as F
    from insightface.utils import face_align
    dev = m.dev
    out = {"frames": int(len(fr))}
    # FID: every 4th frame
    imgs = np.stack([m.resize(f) for f in fr[::4]])  # float32 299x299x3, 0..255
    with torch.no_grad():
        out["incep"] = m.incep(torch.from_numpy(imgs).permute(0, 3, 1, 2).to(dev)).cpu().numpy()
    # FVD / JEDi windows
    vids = []
    # generated: the paper's windows @0/@101/@109. Real Hallo3 clips are 2-18.7 s (median 3.0 s), so few reach frame
    # 125: the real reference is every non-overlapping 16-frame window of each real clip, used for all offsets.
    for o in (range(0, len(fr) - 15, 16) if real else OFFSETS):
        if o + 16 <= len(fr):
            vids.append(torch.from_numpy(fr[o:o + 16].copy()).permute(3, 0, 1, 2).float() / 255)  # C T H W
    out["windows"] = len(vids)
    if vids:
        x = centre224(torch.stack(vids).to(dev))  # N C T 224 224 in [0, 1]
        with torch.no_grad():
            out["i3d"] = m.i3d((x - 0.5) * 2, rescale=False, resize=False, return_features=True).cpu().numpy()
            try:
                out["vjepa"] = m.vjepa.get_feats(x.transpose(1, 2).contiguous())  # B T C H W, [0, 1]
            except Exception as e:  # keep the other metrics if V-JEPA fails; reported in the json
                out["vjepa_error"] = repr(e)[:300]
    # CSIM against the reference frame
    rf = m.biggest(ref_rgb)
    sims = []
    for f in fr[::4]:
        g = m.biggest(f)
        if rf is not None and g is not None:
            sims.append(float(np.dot(rf.normed_embedding, g.normed_embedding)))
    out["csim"] = float(np.mean(sims)) if sims else float("nan")
    out["csim_frames"] = len(sims)
    # sharpness, face aligned (A.9 spirit)
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    sh = []
    for f in fr[::3]:
        g = m.biggest(f)
        if g is None:
            continue
        al = face_align.norm_crop(f, g.kps, 256).astype(np.float32).mean(axis=2)
        box = torch.from_numpy(al[int(0.35 * 256):int(0.95 * 256), int(0.25 * 256):int(0.75 * 256)])[None, None]
        sh.append(float(F.conv2d(box, lap).var()))
    out["sharpness_face"] = float(np.mean(sh)) if sh else float("nan")
    out["sharp_frames"] = len(sh)
    # warping error (RAFT)
    tf = m.raft_w.transforms()
    t = torch.from_numpy(fr.copy()).permute(0, 3, 1, 2).float() / 255  # T C H W [0, 1]
    t = F.interpolate(t, scale_factor=0.5, mode="area")  # half size (cost); WE is reported at this size
    H, W = t.shape[-2:]
    H8, W8 = H // 8 * 8, W // 8 * 8
    t = t[:, :, :H8, :W8]
    res = []
    with torch.no_grad():
        for i in range(0, len(t) - 1, 8):
            a, b = t[i:i + 8], t[i + 1:i + 9]
            k = min(len(a), len(b))
            a, b = a[:k].to(dev), b[:k].to(dev)
            a_in, b_in = tf(a, b)
            flow = m.raft(a_in, b_in)[-1]  # flow a -> b: a(p) ~ b(p + flow)
            yy, xx = torch.meshgrid(torch.arange(H8, device=dev), torch.arange(W8, device=dev), indexing="ij")
            gx = (xx[None] + flow[:, 0]) / (W8 - 1) * 2 - 1
            gy = (yy[None] + flow[:, 1]) / (H8 - 1) * 2 - 1
            warped = F.grid_sample(b, torch.stack([gx, gy], dim=-1), align_corners=True)
            res.append((warped - a).abs().mean(dim=(1, 2, 3)).cpu())
    out["we"] = float(torch.cat(res).mean())
    return out


def feats(which):
    import torch
    man = json.load(open(f"{F1}/manifest.json"))["ids"]
    gsize = "per clip (config a)"
    m = Models("cuda")
    rows, t0 = {}, time.time()
    for r in man:
        path = r["real"] if which == "real" else f"{F1}/gen/{which}/{r['id']}.mp4"
        if not os.path.exists(path):
            print("missing", path, flush=True)
            continue
        if which == "real":  # resampled to 16 fps and scaled to the size AURA generated for this id (config a)
            ga = f"{F1}/gen/a/{r['id']}.mp4"
            p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                           "stream=width,height", "-of", "json", ga], capture_output=True,
                                          text=True).stdout)["streams"][0]
            fr = read_frames(path, size=(p["width"], p["height"]), fps=16)
        else:
            fr = read_frames(path)
        ref = read_frames(r["ref"], n=1)[0]
        rows[r["id"]] = clip_feats(m, fr, ref, real=which == "real")
        print(which, len(rows), r["id"], {k: round(v, 4) for k, v in rows[r["id"]].items() if isinstance(v, float)},
              f"{time.time() - t0:.0f} s", flush=True)
    os.makedirs(f"{F1}/feats", exist_ok=True)
    np.savez(f"{F1}/feats/{which}.npz", data=np.array([rows], dtype=object),
             info=np.array([{"gen_size_wxh": gsize, "ort_providers": m.ort_providers,
                             "raft_weights": str(m.raft_w), "seconds": time.time() - t0}], dtype=object))
    return rows


def frechet(f1, f2):
    from scipy.linalg import sqrtm
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    cs, _ = sqrtm(s1 @ s2, disp=False)
    return float(np.real(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs)))


def mmd_jedi(x, y):
    from sklearn.metrics.pairwise import polynomial_kernel
    k = lambda a, b: polynomial_kernel(a, b, degree=2, gamma=None, coef0=0)  # noqa: E731
    return float((k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()) * 100)


def load(which):
    z = np.load(f"{F1}/feats/{which}.npz", allow_pickle=True)
    return z["data"][0], z["info"][0]


def set_metrics(g, real, ids):
    out = {"fid": frechet(np.concatenate([g[i]["incep"] for i in ids]), np.concatenate([real[i]["incep"] for i in ids]))}
    fv, jd = [], []
    r_i3d = np.concatenate([real[i]["i3d"] for i in ids if real[i]["windows"]])
    has_vj = all("vjepa" in real[i] for i in ids if real[i]["windows"])
    r_vj = np.concatenate([real[i]["vjepa"] for i in ids if real[i]["windows"]]) if has_vj else None
    out["n_real_windows"] = int(len(r_i3d))
    for k, o in enumerate(OFFSETS):
        use = [i for i in ids if g[i]["windows"] > k]
        fv.append(frechet(np.stack([g[i]["i3d"][k] for i in use]), r_i3d))
        if has_vj and all("vjepa" in g[i] for i in use):
            jd.append(mmd_jedi(r_vj, np.stack([g[i]["vjepa"][k] for i in use])))
            out[f"jedi@{o}"] = jd[-1]
        out[f"fvd@{o}"], out[f"n@{o}"] = fv[-1], len(use)
    out["fvd_mean"] = float(np.mean(fv))
    out["jedi_mean"] = float(np.mean(jd)) if len(jd) == len(OFFSETS) else float("nan")
    return out


def boot_ci(vals, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(v))]


def syncnet_rows(cfg):
    import glob
    rows = {}
    for f in sorted(glob.glob(f"results/syncnet_f1_{cfg}_*.json")):
        for c in json.load(open(f))["clips"]:
            if c.get("tracks"):  # the longest face track of the clip
                t = max(c["tracks"], key=lambda t: t["frames"])
                rows[c["name"]] = {"lse_c": t["lse_c"], "lse_d": t["lse_d"], "offset": t["av_offset_frames"]}
    return rows


def score(n_boot_set=200):
    real, rinfo = load("real")
    sets = {s: load(s) for s in SETS[1:] if os.path.exists(f"{F1}/feats/{s}.npz")}
    ids = sorted(set(real).intersection(*[set(g) for g, _ in sets.values()]))
    res = {"ids": len(ids), "real_info": rinfo, "sets": {}, "per_clip_means": {}, "paired_vs_a": {}, "bootstrap": {}}
    rng = np.random.default_rng(0)
    boots = [rng.choice(len(ids), len(ids)) for _ in range(n_boot_set)]
    for s, (g, info) in sets.items():
        res["sets"][s] = set_metrics(g, real, ids)
        res["sets"][s]["info"] = info
        bs = {"fid": [], "fvd_mean": [], "jedi_mean": []}
        for b in boots:
            # duplicates make the covariance degenerate; FID-style bootstraps are known to be biased, used only for CIs
            idb = [ids[i] for i in b]
            m = set_metrics(g, real, idb)
            for k in bs:
                bs[k].append(m[k])
        res["bootstrap"][s] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
        print(s, {k: round(v, 3) for k, v in res["sets"][s].items() if isinstance(v, float)}, flush=True)
    per = {"real": real, **{s: g for s, (g, _) in sets.items()}}
    sync = {s: syncnet_rows(s) for s in per}
    for s, g in per.items():
        res["per_clip_means"][s] = {k: boot_ci([g[i][k] for i in ids]) for k in ("csim", "we", "sharpness_face")}
        for k in ("lse_c", "lse_d"):
            v = [sync[s][i][k] for i in ids if i in sync[s] and sync[s][i].get(k) is not None]
            res["per_clip_means"][s][k] = boot_ci(v) if v else None
    for s in per:
        if s in ("a", "real"):
            continue
        d = {}
        for k in ("csim", "we", "sharpness_face"):
            d[k] = boot_ci([per[s][i][k] - per["a"][i][k] for i in ids])
        for k in ("lse_c", "lse_d"):
            both = [i for i in ids if i in sync[s] and i in sync["a"] and sync[s][i].get(k) is not None
                    and sync["a"][i].get(k) is not None]
            d[k] = boot_ci([sync[s][i][k] - sync["a"][i][k] for i in both]) if both else None
        res["paired_vs_a"][s] = d
    return res


def main():
    from datetime import datetime, timedelta, timezone
    import importlib.metadata as md
    step = sys.argv[1]
    meta = {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
            "machine": os.environ.get("KAO_MACHINE"), "kao_git": os.environ.get("KAO_GIT"),
            "command": " ".join(["python"] + sys.argv)}
    if step == "feats":
        import torch
        meta.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    packages={p: md.version(p) for p in ("clean-fid", "insightface", "onnxruntime-gpu", "videojedi",
                                                         "torchvision", "scikit-learn", "scipy")})
        rows = feats(sys.argv[2])
        out = {"set": sys.argv[2], "clips": len(rows), "metadata": meta,
               "means": {k: float(np.nanmean([r[k] for r in rows.values()])) for k in ("csim", "we", "sharpness_face")}}
        os.makedirs("results", exist_ok=True)
        json.dump(out, open(f"results/f1_feats_{sys.argv[2]}.json", "w"), indent=1)
        return out
    res = score()
    res["metadata"] = meta
    res["notes"] = __doc__
    json.dump(res, open("results/f1_scores.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    a = np.random.default_rng(1).normal(size=(500, 8))
    assert abs(frechet(a, a)) < 1e-6 and frechet(a, a + 1.0) > 7.9
    assert abs(mmd_jedi(a, a)) < 1e-9
    out = main()
    if sys.argv[1] == "feats":
        assert out["clips"] >= 95, out["clips"]
    else:
        assert out["ids"] >= 95 and set(out["sets"]) >= {"a", "b"}
    print("ok")
