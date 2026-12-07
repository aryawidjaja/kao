"""Pilot 1: can AURA-1.3B's Stage-1 student learn a 1-latent (0.25 s) chunk mask? (short_chunk_plan.md, Option A)

Stage-1-style regression (AURA arXiv 2611.26540 Sec. 3.3): every chunk of a teacher ODE trajectory gets its own
noise level from the cached points {1000, 745, 498, 255, 0}; the student predicts velocity, x0 = x_t - sigma(t) v,
and the loss is MSE to the teacher's clean latent. Two arms, identical except the chunk mask:
  control  4 latents per chunk, window 2 (anchor block + previous + current), as AURA was trained
  student  1 latent per chunk, window 4 (anchor latent + 3 previous + current) = inference patch fpb1w4
Init: kyutai/AURA-1.3B stage1_ode/step-40000_merged. LoRA rank 128 / alpha 128 on self- and cross-attention q,k,v,o
of the 30 blocks and on the audio-injector attention; time embedding, time projection and head unfrozen
(Table 7 and the released launch_config.json). Base Linear weights frozen in bf16.

The forward is kao's own code around the installed `aura` modules (AURA's code is Snap Non-Commercial; nothing is
copied). All chunks of a clip are processed in one pass with chunks as the batch dimension; each chunk carries its
own copy of the reference-frame tokens, so every chunk sees exactly what AURA's streaming forward sees
(aura/model.py:141-167: noisy + reference queries attend to [anchor | past | current | reference] keys).
`selfcheck` asserts that this equals AURA's own KV-cache forward on real data.

Modes:
  selfcheck   features (Mimi, T5), equivalence vs AURA's forward, Kyutai val_loss reproduction, s/clip timing
  train       one arm; logs the loss curve and held-out losses; saves LoRA + unfrozen params to the work Volume
"""

import argparse
import json
import math
import os
import sys
import time
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))

LEVELS = (1000, 745, 498, 255, 0)
KEYS = {1000: "noises", 745: "inter745", 498: "inter498", 255: "inter255", 0: "video_lat"}
DATA = "/work/pilot1/aura_dataset_val/data/aura-1.3b/validation"
FEATS = "/work/pilot1/feats.pt"
RUNS = "/work/pilot1/runs"
STAGE1 = "stage1_ode/step-40000_merged.safetensors"
GENERIC_PROMPT = "a person is talking"  # the teacher's generic prompt (dataset card)
KYUTAI_S1_VAL_LOSS = 0.005927564110606909  # stage1_ode/step-40000.metrics.jsonl, last val_loss row
ARMS = {"control": (4, 2), "student": (1, 4)}  # (latent frames per chunk, kv window incl. current)


# ----------------------------------------------------------------------------------------------- model


def load_dit(checkpoint_name=STAGE1, device="cuda"):
    from aura.configs import CONFIGS
    from aura.model import AuraDiT
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg = CONFIGS["aura-1.3b"]
    rev = os.environ.get("KAO_AURA_HF_REV")
    sd = load_file(hf_hub_download(cfg.repo, checkpoint_name, revision=rev))
    sd = {k: v for k, v in sd.items() if not k.startswith("frame_packer.")}
    sd["trainable_cond_mask.weight"] = sd["trainable_cond_mask.weight"][:2]  # rows used when streaming
    with torch.device("meta"):
        model = AuraDiT(cfg)
    missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.requires_grad_(False).to(device)
    model.freqs = model.freqs.to(device)
    return model


def bf16_frozen_linears(model):
    """Frozen base Linears of blocks + audio injector in bf16 (as bench/aura_patches.bf16_linear: autocast would
    round them to the same bf16 values on every call)."""
    for root in (model.blocks, model.audio_injector):
        for m in root.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = m.weight.data.to(torch.bfloat16)
                if m.bias is not None:
                    m.bias.data = m.bias.data.to(torch.bfloat16)


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) B A x, with A Kaiming-uniform and B = 0 (so training starts at the base model)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    @property
    def weight(self):  # aura code reads .weight only through the module call; kept for introspection
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merged_weight(self):
        return self.base.weight.float() + self.scale * (self.B.float() @ self.A.float())


def lora_targets(model):
    out = []
    for i, blk in enumerate(model.blocks):
        for a in ("self_attn", "cross_attn"):
            for p in ("q", "k", "v", "o"):
                out.append((getattr(blk, a), p, f"blocks.{i}.{a}.{p}"))
    for j, att in enumerate(model.audio_injector.injector):
        for p in ("q", "k", "v", "o"):
            out.append((att, p, f"audio_injector.injector.{j}.{p}"))
    return out


UNFROZEN = ("time_embedding", "time_projection", "head")


def add_lora(model, rank=128, alpha=128.0):
    names = []
    for parent, attr, name in lora_targets(model):
        setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha))
        names.append(name)
    for n in UNFROZEN:
        getattr(model, n).requires_grad_(True)
    return names


def trainable_state(model):
    """LoRA factors + unfrozen params (what a run saves)."""
    sd = {}
    for parent, attr, name in lora_targets(model):
        m = getattr(parent, attr)
        sd[f"{name}.lora_A"], sd[f"{name}.lora_B"] = m.A.detach().float().cpu(), m.B.detach().float().cpu()
    for n in UNFROZEN:
        for k, v in getattr(model, n).state_dict().items():
            sd[f"{n}.{k}"] = v.detach().float().cpu()
    return sd


def merge_into(model, sd, rank=128, alpha=128.0):
    """Merge a saved trainable_state into a plain AuraDiT (fp32 weights, e.g. the pipeline's Aura.model)."""
    scale = alpha / rank
    n = 0
    for parent, attr, name in lora_targets(model):
        lin = getattr(parent, attr)
        a, b = sd[f"{name}.lora_A"].to(lin.weight.device), sd[f"{name}.lora_B"].to(lin.weight.device)
        lin.weight.data = (lin.weight.data.float() + scale * (b @ a)).to(lin.weight.dtype)
        n += 1
    for name in UNFROZEN:
        mod = getattr(model, name)
        cur = mod.state_dict()
        mod.load_state_dict({k: sd[f"{name}.{k}"].to(cur[k].device, cur[k].dtype) for k in cur})
    return n


# --------------------------------------------------------------------------------------------- forward


def _rot(x, cs):
    """RoPE in fp32 (AURA rotates in float64 and casts back, model.py:57-65; attention then rounds to bf16)."""
    cos, sin = cs
    b, s, n, d = x.shape
    x2 = x.float().reshape(b, s, n, d // 2, 2)
    xr, xi = x2[..., 0], x2[..., 1]
    return torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).reshape(b, s, n, d)


def _rope_table(model, frames, h, w):
    from aura.model import rope_freqs

    f = torch.view_as_real(rope_freqs(model.freqs, frames, h, w)).float()  # [1, L, 1, 64, 2]
    return f[..., 0], f[..., 1]


def _sdpa(q, k, v):
    """[L, H, D] each -> [Lq, H, D]; bf16 attention, as aura.model.attention."""
    q, k, v = (u.to(torch.bfloat16).transpose(0, 1)[None] for u in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1)


def _cross(att, x, ctx_kv):
    b, n, d = x.shape[0], att.num_heads, att.head_dim
    q = att.norm_q(att.q(x)).view(b, -1, n, d).to(torch.bfloat16).transpose(1, 2)
    k, v = (u.expand(b, -1, -1, -1) for u in ctx_kv)
    return att.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


def key_sets(nc, window):
    """Chunks whose keys chunk c attends to: anchor chunk 0 and the last `window` chunks incl. c
    (aura/kv_cache.py:73-81 key_frame_indices)."""
    return [sorted({0, *range(max(1, c - window + 1), c + 1)}) for c in range(nc)]


def _block(model, i, ks, en, er, ctx, rope_n, rope_r, past, record, audio, fpb, noisy, ref):
    blk = model.blocks[i]
    nc, ln, c = noisy.shape
    with torch.autocast("cuda", dtype=torch.float32):
        mn = (blk.modulation + en).chunk(6, dim=1)  # each [nc, 1, C]
        mr = (blk.modulation + er).chunk(6, dim=1)  # each [1, 1, C]
    yn = blk.norm1(noisy).float() * (1 + mn[1]) + mn[0]
    yr = blk.norm1(ref).float() * (1 + mr[1]) + mr[0]
    qn, kn, vn = blk.self_attn.project(yn, yn)
    qr, kr, vr = blk.self_attn.project(yr, yr)
    qn, kn = _rot(qn, rope_n), _rot(kn, rope_n).to(torch.bfloat16)
    qr, kr = _rot(qr, rope_r), _rot(kr, rope_r).to(torch.bfloat16)
    vn, vr = vn.to(torch.bfloat16), vr.to(torch.bfloat16)
    if record is not None:
        record.append((kn.detach(), vn.detach()))
    on, orf = [], []
    for ci in range(nc):
        src = [(past[0][j], past[1][j]) if (past is not None and j != ci) else (kn[j], vn[j]) for j in ks[ci]]
        k = torch.cat([s[0] for s in src] + [kr[ci]])
        v = torch.cat([s[1] for s in src] + [vr[ci]])
        o = _sdpa(torch.cat([qn[ci], qr[ci]]), k, v)
        on.append(o[:ln])
        orf.append(o[ln:])
    yn = blk.self_attn.o(torch.stack(on).flatten(2))
    yr = blk.self_attn.o(torch.stack(orf).flatten(2))
    with torch.autocast("cuda", dtype=torch.float32):
        noisy = noisy + yn * mn[2]
        ref = ref + yr * mr[2]
    att = blk.cross_attn
    ctx_kv = (att.norm_k(att.k(ctx)).view(1, -1, att.num_heads, att.head_dim).to(torch.bfloat16).transpose(1, 2),
              att.v(ctx).view(1, -1, att.num_heads, att.head_dim).to(torch.bfloat16).transpose(1, 2))
    noisy = noisy + _cross(att, blk.norm3(noisy), ctx_kv)
    ref = ref + _cross(att, blk.norm3(ref), ctx_kv)
    yn = blk.ffn(blk.norm2(noisy).float() * (1 + mn[4]) + mn[3])
    yr = blk.ffn(blk.norm2(ref).float() * (1 + mr[4]) + mr[3])
    with torch.autocast("cuda", dtype=torch.float32):
        noisy = noisy + yn * mn[5]
        ref = ref + yr * mr[5]
    if i in model.inject_id:
        j = model.inject_id[i]
        ag, al = audio  # [F, C], [F, 5, C]
        y = noisy.reshape(nc * fpb, ln // fpb, c)
        y = model.audio_injector.injector_adain_layers[j](y, ag)
        y = model.audio_injector.injector[j](y, al)
        noisy = noisy + y.reshape(nc, ln, c)
    return noisy, ref


def encode_audio_chunks(model, feats, fpb, n_lat):
    """feats [1, 1, 512, >= 4 * n_lat] video-rate features -> per-latent (global [F, C], local [F, 5, C]),
    encoding chunk by chunk exactly as the pipeline does (pipeline.py:146, model.py:287-296)."""
    g, l = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for c in range(n_lat // fpb):
            a, b = model.encode_audio(feats[..., 4 * fpb * c: 4 * fpb * (c + 1)].to(torch.bfloat16))
            g.append(a)
            l.append(b)
    return torch.cat(g, 1)[0, :, 0].float(), torch.cat(l, 1)[0].float()


def dit_forward(model, x_t, t_chunks, fpb, window, ctx, ref_lat, audio, past=None, record=None, ckpt=False):
    """Velocity for a whole clip. x_t [16, F, h, w] (chunk c at level t_chunks[c]); ctx [L, 4096] text embedding;
    ref_lat [1, 16, 1, h, w]; audio from encode_audio_chunks. past: per-layer (k, v) [nc, Ln, H, D] used as the
    keys of every OTHER chunk (inference-like evaluation: the cache holds past chunks at their own level).
    record: list that receives this pass's per-layer (k, v)."""
    cfg = model.cfg
    n_lat = x_t.shape[1]
    nc = n_lat // fpb
    assert nc * fpb == n_lat
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xe = model.patch_embedding(x_t[None])  # [1, C, F, h, w]
        h, w = xe.shape[-2:]
        p = h * w
        noisy = xe[0].flatten(2).permute(1, 2, 0).reshape(nc, fpb * p, cfg.dim)
        ref = model.patch_embedding(ref_lat).flatten(2).transpose(1, 2)
        cm = model.trainable_cond_mask.weight
        noisy = noisy + cm[0].to(noisy.dtype)
        ref = (ref + cm[1].to(ref.dtype)).expand(nc, -1, -1)
        with torch.autocast("cuda", dtype=torch.float32):
            from aura.model import sinusoidal_embedding_1d

            tt = torch.tensor(list(t_chunks) + [0], device=x_t.device)
            e = model.time_embedding(sinusoidal_embedding_1d(256, tt).float())  # [nc + 1, C]
            e0 = model.time_projection(e).unflatten(1, (6, cfg.dim))  # [nc + 1, 6, C]
        en, er = e0[:nc], e0[nc:]
        ctx = model.text_embedding(torch.cat([ctx, ctx.new_zeros(512 - ctx.size(0), ctx.size(1))])[None])
        rn = _rope_table(model, list(range(n_lat)), h, w)
        rope_n = tuple(u.reshape(nc, fpb * p, 1, -1) for u in rn)
        rope_r = _rope_table(model, [cfg.ref_rope_offset], h, w)  # ref at 30 in a 20-latent segment
        ks = key_sets(nc, window)
        for i in range(len(model.blocks)):
            fn = partial(_block, model, i, ks, en, er, ctx, rope_n, rope_r, None if past is None else past[i],
                         record, audio, fpb)
            if ckpt:
                noisy, ref = checkpoint(fn, noisy, ref, use_reentrant=False)
            else:
                noisy, ref = fn(noisy, ref)
        out = model.head(noisy, e[:nc])  # [nc, Ln, 64]
        return model.unpatchify(out.reshape(n_lat * p, -1), (n_lat, h, w)).float()


# ------------------------------------------------------------------------------------------------ data


def sigma_of(t):
    from aura.pipeline import FlowSchedule

    return FlowSchedule().sigma(t)


def split_ids(rows, every=5):
    """Deterministic held-out split: every 5th id in sorted order -> 40 of 200 held out."""
    ids = sorted(r["id"] for r in rows)
    held = set(ids[::every])
    return [i for i in ids if i not in held], sorted(held)


def load_rows():
    with open(f"{DATA}/metadata.jsonl") as f:
        return [json.loads(line) for line in f]


def load_clip(row, n_lat):
    from safetensors.torch import load_file

    d = load_file(f"{DATA}/{row['ode']}")
    return {t: d[k][:, :n_lat].float().contiguous() for t, k in KEYS.items()}


def build_xt(clip, levels, fpb):
    return torch.cat([clip[t][:, c * fpb:(c + 1) * fpb] for c, t in enumerate(levels)], dim=1)


def x0_loss(v, x_t, levels, fpb, target, per_latent=False):
    sig = torch.tensor([sigma_of(t) for t in levels for _ in range(fpb)], device=v.device).view(1, -1, 1, 1)
    x0 = x_t - sig * v
    if per_latent:
        return ((x0 - target) ** 2).mean(dim=(0, 2, 3))
    return F.mse_loss(x0, target)


# -------------------------------------------------------------------------------------------- features


def make_features(device="cuda"):
    """Mimi features of the 200 validation wavs (video rate, 16 fps) and the T5 embedding of the generic prompt."""
    if os.path.exists(FEATS):
        return torch.load(FEATS)
    import soundfile as sf
    from aura.audio import MimiFeatures, to_video_rate
    from aura.configs import CONFIGS
    from aura.wan.t5 import T5EncoderModel
    from huggingface_hub import snapshot_download

    cfg = CONFIGS["aura-1.3b"]
    rows = load_rows()
    mimi = MimiFeatures(device)
    feats, dur = {}, {}
    for r in rows:
        f = mimi(f"{DATA}/{r['audio']}")
        v, _ = to_video_rate(f, cfg.fps, 4 * cfg.frames_per_block)
        out = torch.zeros(1, 1, 512, 80)
        n = min(80, v.shape[-1])
        out[..., :n] = v[..., :n].cpu()
        feats[r["id"]] = out
        info = sf.info(f"{DATA}/{r['audio']}")
        dur[r["id"]] = info.frames / info.samplerate
    del mimi
    wan = snapshot_download(cfg.wan_repo, allow_patterns=["models_t5_umt5-xxl-enc-bf16.pth", "google/*"])
    t5 = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device="cpu",
                        checkpoint_path=f"{wan}/models_t5_umt5-xxl-enc-bf16.pth", tokenizer_path=f"{wan}/google/umt5-xxl")
    t5.model.to(device)
    t5.device = device
    with torch.no_grad():
        ctx = t5([GENERIC_PROMPT], device)[0].float().cpu()
    del t5
    torch.cuda.empty_cache()
    out = {"feats": feats, "audio_seconds": dur, "ctx_generic": ctx, "prompt": GENERIC_PROMPT}
    torch.save(out, FEATS)
    return out


# ------------------------------------------------------------------------------------------ evaluation


@torch.no_grad()
def evaluate(model, clips, feats, ctx, fpb, window, seed=1234):
    """Held-out losses per clip:
    infer_like[t]  every chunk at level t, past chunks' keys from the teacher's t=255 state (what AURA's cache
                   holds at inference: the last step's input); t=255 is the plain all-255 pass
    mixed          Kyutai-style: each chunk at a random level from {1000, 745, 498, 255, 0} (fixed seed)"""
    g = torch.Generator().manual_seed(seed)
    res = {"infer_like": {str(t): [] for t in LEVELS[:4]}, "mixed": [], "per_latent_t1000": []}
    for cid, clip in clips:
        n_lat = clip[0].shape[1]
        nc = n_lat // fpb
        cl = {t: x.cuda() for t, x in clip.items()}
        ref = cl[0][:, :1][None]
        audio = encode_audio_chunks(model, feats[cid].cuda(), fpb, n_lat)
        rec = []
        lv = [255] * nc
        v = dit_forward(model, cl[255], lv, fpb, window, ctx, ref, audio, record=rec)
        res["infer_like"]["255"].append(x0_loss(v, cl[255], lv, fpb, cl[0]).item())
        past = [(k, vv) for k, vv in rec]
        for t in (1000, 745, 498):
            lv = [t] * nc
            v = dit_forward(model, cl[t], lv, fpb, window, ctx, ref, audio, past=past)
            res["infer_like"][str(t)].append(x0_loss(v, cl[t], lv, fpb, cl[0]).item())
            if t == 1000:
                res["per_latent_t1000"].append(x0_loss(v, cl[t], lv, fpb, cl[0], per_latent=True).cpu().tolist())
        del rec, past
        lv = [LEVELS[int(i)] for i in torch.randint(0, 5, (nc,), generator=g)]
        x = build_xt(cl, lv, fpb)
        v = dit_forward(model, x, lv, fpb, window, ctx, ref, audio)
        res["mixed"].append(x0_loss(v, x, lv, fpb, cl[0]).item())
    summ = {"mixed_mean": float(np.mean(res["mixed"])),
            "infer_like_mean": {t: float(np.mean(v)) for t, v in res["infer_like"].items()},
            "per_latent_t1000_mean": np.mean(res["per_latent_t1000"], axis=0).tolist()}
    summ["infer_like_avg4"] = float(np.mean(list(summ["infer_like_mean"].values())))
    return summ, res


def bootstrap_diff(a, b, n=2000, seed=0):
    """Paired bootstrap 95% CI of mean(a - b) over clips."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


# --------------------------------------------------------------------------------------------- modes


def selfcheck(args):
    from aura.kv_cache import KVCache
    from aura_bench import metadata

    out = {"what": "pilot1 selfcheck", "metadata": metadata(args)}
    t0 = time.perf_counter()
    fe = make_features()
    out["features_s"] = time.perf_counter() - t0
    out["audio_seconds"] = {"min": min(fe["audio_seconds"].values()), "max": max(fe["audio_seconds"].values()),
                            "median": float(np.median(list(fe["audio_seconds"].values())))}
    ctx = fe["ctx_generic"].cuda()
    rows = load_rows()
    train_ids, held = split_ids(rows)
    byid = {r["id"]: r for r in rows}
    model = load_dit()
    bf16_frozen_linears(model)
    cfg = model.cfg

    # 1. equivalence with AURA's own streaming forward (KV cache), all chunks at one level
    eq = {}
    clip = {t: x.cuda() for t, x in load_clip(byid[held[0]], 12).items()}
    ref = clip[0][:, :1][None]
    for arm, (fpb, window) in ARMS.items():
        n_lat = 12 if fpb == 4 else 8
        x = clip[498][:, :n_lat]
        audio = encode_audio_chunks(model, fe["feats"][held[0]].cuda(), fpb, n_lat)
        with torch.no_grad():
            mine = dit_forward(model, x, [498] * (n_lat // fpb), fpb, window, ctx, ref, audio)
            p = (x.shape[2] // 2) * (x.shape[3] // 2)
            kv = KVCache(cfg.num_layers, cfg.num_heads, cfg.dim // cfg.num_heads, p, fpb, window,
                         cfg.segment_frames, cfg.ref_rope_offset, cfg.segment_frames // fpb - 1, device="cuda")
            ref_out = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for c in range(n_lat // fpb):
                    at = model.encode_audio(fe["feats"][held[0]][..., 4 * fpb * c: 4 * fpb * (c + 1)].cuda()
                                            .to(torch.bfloat16))
                    ref_out.append(model(x[:, c * fpb:(c + 1) * fpb], torch.full((1,), 498, device="cuda"),
                                         ctx, ref, at, kv))
                    kv.advance()
            ref_v = torch.cat(ref_out, 1)
        rel = ((mine - ref_v).norm() / ref_v.norm()).item()
        per_chunk = [((mine[:, s:s + fpb] - ref_v[:, s:s + fpb]).norm() / ref_v[:, s:s + fpb].norm()).item()
                     for s in range(0, n_lat, fpb)]
        eq[arm] = {"latents": n_lat, "rel_l2_err": rel, "rel_l2_err_per_chunk": per_chunk}
        print(f"equivalence {arm}: rel L2 err {rel:.4g} per chunk {np.round(per_chunk, 4).tolist()}", flush=True)
    out["equivalence_vs_aura_forward"] = eq

    # 2. Kyutai's Stage 1 val_loss with the released Stage 1 weights, 4-latent mask, 20 latents
    g = torch.Generator().manual_seed(0)
    losses, per_level = [], {t: [] for t in LEVELS}
    for cid in sorted(byid)[: args.n_val]:
        cl = {t: x.cuda() for t, x in load_clip(byid[cid], 20).items()}
        audio = encode_audio_chunks(model, fe["feats"][cid].cuda(), 4, 20)
        lv = [LEVELS[int(i)] for i in torch.randint(0, 5, (5,), generator=g)]
        x = build_xt(cl, lv, 4)
        with torch.no_grad():
            v = dit_forward(model, x, lv, 4, 2, ctx, cl[0][:, :1][None], audio)
            pl = x0_loss(v, x, lv, 4, cl[0], per_latent=True)
        losses.append(pl.mean().item())
        for c, t in enumerate(lv):
            per_level[t].append(pl[4 * c:4 * c + 4].mean().item())
    out["val_loss_repro"] = {"n_clips": len(losses), "mean": float(np.mean(losses)), "kyutai_val_loss": KYUTAI_S1_VAL_LOSS,
                             "ratio": float(np.mean(losses) / KYUTAI_S1_VAL_LOSS),
                             "per_level_mean": {str(t): (float(np.mean(v)) if v else None) for t, v in per_level.items()},
                             "note": "ref latent = teacher video_lat frame 0; prompt = generic for every clip"}
    print("val loss repro", out["val_loss_repro"], flush=True)

    # 3. timing of one training micro-step (fwd + bwd, gradient checkpointing) per arm and clip length
    add_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    out["trainable_params"] = int(sum(p.numel() for p in params))
    timing = {}
    for n_lat in args.time_latents:
        cl = {t: x.cuda() for t, x in load_clip(byid[train_ids[0]], n_lat).items()}
        for arm, (fpb, window) in ARMS.items():
            audio = encode_audio_chunks(model, fe["feats"][train_ids[0]].cuda(), fpb, n_lat)
            ts = []
            torch.cuda.reset_peak_memory_stats()
            for rep in range(3):
                lv = [LEVELS[(rep + c) % 5] for c in range(n_lat // fpb)]
                x = build_xt(cl, lv, fpb)
                torch.cuda.synchronize()
                s = time.perf_counter()
                v = dit_forward(model, x, lv, fpb, window, ctx, cl[0][:, :1][None], audio, ckpt=True)
                x0_loss(v, x, lv, fpb, cl[0]).backward()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - s)
                for q in params:
                    q.grad = None
            timing[f"{arm}_lat{n_lat}"] = {"s_per_clip_runs": ts, "s_per_clip_warm": float(np.mean(ts[1:])),
                                          "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            print(arm, n_lat, timing[f"{arm}_lat{n_lat}"], flush=True)
    out["train_step_timing"] = timing
    os.makedirs("results", exist_ok=True)
    with open("results/pilot_stage1_selfcheck.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


def train(args):
    from aura_bench import metadata
    from safetensors.torch import save_file

    fpb, window = ARMS[args.arm]
    torch.manual_seed(args.seed)
    fe = make_features()
    ctx = fe["ctx_generic"].cuda()
    rows = load_rows()
    byid = {r["id"]: r for r in rows}
    train_ids, held = split_ids(rows)
    train_ids = train_ids[: args.n_train]
    held = held[: args.n_held]
    t0 = time.perf_counter()
    data = {i: load_clip(byid[i], args.latents) for i in train_ids}
    hdata = [(i, load_clip(byid[i], args.latents)) for i in held]
    load_s = time.perf_counter() - t0
    model = load_dit()
    bf16_frozen_linears(model)
    add_lora(model, args.rank, args.alpha)
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith(".A") or n.endswith(".B"))]
    other_p = [p for n, p in model.named_parameters() if p.requires_grad and not (n.endswith(".A") or n.endswith(".B"))]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": args.lr * args.lora_lr_scale},
                             {"params": other_p, "lr": args.lr}], betas=(0.9, 0.999), weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    feats = {i: fe["feats"][i] for i in list(data) + held}
    run = {"what": f"pilot1 Stage-1 regression, arm {args.arm}", "metadata": metadata(args), "config": vars(args),
           "arm": {"latent_frames_per_chunk": fpb, "kv_window": window, "chunk_seconds": 4 * fpb / 16},
           "data": {"dataset": "kyutai/AURA-Dataset config aura-1.3b split validation (CC BY-NC 4.0)",
                    "revision": os.environ.get("KAO_DATASET_REV"), "train_ids": train_ids, "held_out_ids": held,
                    "latents_per_clip": args.latents, "resolution_latent": [64, 96], "resolution_video": "768x512",
                    "ref_latent": "teacher video_lat latent frame 0 (Hallo3 frame 0 not used)",
                    "prompt": GENERIC_PROMPT + " for every clip (caption prompts need Hallo3; not used)",
                    "load_s": load_s},
           "init": f"kyutai/AURA-1.3B {STAGE1} @ {os.environ.get('KAO_AURA_HF_REV')}",
           "trainable_params": int(sum(p.numel() for p in lora_p + other_p)), "log": [], "held_out": {}}
    print("trainable params", run["trainable_params"], flush=True)

    def held_eval(tag):
        model.eval()
        s = time.perf_counter()
        summ, per = evaluate(model, hdata, feats, ctx, fpb, window)
        run["held_out"][tag] = {"summary": summ, "per_clip": per, "eval_s": time.perf_counter() - s}
        print(f"held-out {tag}: mixed {summ['mixed_mean']:.5f} infer-like {summ['infer_like_mean']} "
              f"({time.perf_counter() - s:.0f} s)", flush=True)
        model.train()

    if not args.skip_eval0:
        held_eval("step0")
    order_rng = np.random.default_rng(args.seed)
    level_rng = torch.Generator().manual_seed(args.seed + 1)
    order = []
    t_train = time.perf_counter()
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / max(1, args.warmup))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * warm
        s = time.perf_counter()
        tot = 0.0
        for _ in range(args.batch):
            if not order:
                order = list(order_rng.permutation(train_ids))
            cid = order.pop()
            cl = {t: x.cuda(non_blocking=True) for t, x in data[cid].items()}
            nc = args.latents // fpb
            lv = [LEVELS[int(i)] for i in torch.randint(0, 5, (nc,), generator=level_rng)]
            x = build_xt(cl, lv, fpb)
            audio = encode_audio_chunks(model, feats[cid].cuda(), fpb, args.latents)
            v = dit_forward(model, x, lv, fpb, window, ctx, cl[0][:, :1][None], audio, ckpt=True)
            loss = x0_loss(v, x, lv, fpb, cl[0])
            (loss / args.batch).backward()
            tot += loss.item() / args.batch
        gn = torch.nn.utils.clip_grad_norm_(lora_p + other_p, args.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - s
        run["log"].append({"step": step, "loss": tot, "grad_norm": gn, "lr_lora": opt.param_groups[0]["lr"],
                           "step_s": dt, "elapsed_s": time.perf_counter() - t_train})
        if step % 5 == 0 or step == 1:
            print(f"step {step} loss {tot:.5f} gn {gn:.3f} {dt:.1f} s/step", flush=True)
        if args.budget_s and time.perf_counter() - t_train > args.budget_s:
            run["stopped_early"] = f"training-time budget {args.budget_s} s reached at step {step}"
            print(run["stopped_early"], flush=True)
            break
    run["train_s"] = time.perf_counter() - t_train
    run["steps_done"] = run["log"][-1]["step"]
    os.makedirs(f"{RUNS}/{args.tag}", exist_ok=True)
    save_file(trainable_state(model), f"{RUNS}/{args.tag}/trainable.safetensors")
    run["saved"] = f"{RUNS}/{args.tag}/trainable.safetensors"
    held_eval("final")
    run["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if "step0" in run["held_out"]:
        a = run["held_out"]["final"]["per_clip"]
        b = run["held_out"]["step0"]["per_clip"]
        run["final_minus_step0"] = {"mixed": bootstrap_diff(a["mixed"], b["mixed"]),
                                    **{f"infer_like_{t}": bootstrap_diff(a["infer_like"][t], b["infer_like"][t])
                                       for t in a["infer_like"]}}
    with open(f"results/pilot_stage1_train_{args.tag}.json", "w") as f:
        json.dump(run, f, indent=1)
    return run


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["selfcheck", "train"])
    p.add_argument("--arm", choices=list(ARMS), default="control")
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=1824)  # Kyutai's Stage 1 seed (launch_config.json)
    p.add_argument("--latents", type=int, default=12)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)  # launch_config: learning_rate 1e-5, lora_lr_scale 10
    p.add_argument("--lora_lr_scale", type=float, default=10.0)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--alpha", type=float, default=128.0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--n_train", type=int, default=160)
    p.add_argument("--n_held", type=int, default=40)
    p.add_argument("--n_val", type=int, default=20)
    p.add_argument("--budget_s", type=float, default=0.0)
    p.add_argument("--skip_eval0", action="store_true")
    p.add_argument("--time_latents", type=int, nargs="*", default=[20, 12])
    args = p.parse_args(argv)
    args.tag = args.tag or args.arm
    return args, (selfcheck(args) if args.mode == "selfcheck" else train(args))


if __name__ == "__main__":
    # CPU-only checks of the pieces that need no weights
    assert key_sets(5, 2) == [[0], [0, 1], [0, 1, 2], [0, 2, 3], [0, 3, 4]]  # anchor + previous + current
    assert key_sets(6, 4)[5] == [0, 2, 3, 4, 5]  # fpb1w4: anchor + 3 previous + current
    lin = nn.Linear(8, 4)
    lo = LoRALinear(lin, 2, 2.0)
    xx = torch.randn(3, 8)
    assert torch.allclose(lo(xx), lin(xx))  # B = 0 at init
    lo.B.data.normal_()
    assert torch.allclose(lo(xx), F.linear(xx, lo.merged_weight(), lin.bias), atol=1e-5)
    if len(sys.argv) > 1:
        args, out = main()
        if args.mode == "selfcheck":
            for arm, r in out["equivalence_vs_aura_forward"].items():
                assert r["rel_l2_err"] < 0.03, (arm, r)
            print("val_loss ratio to Kyutai's", out["val_loss_repro"]["ratio"])
        else:
            assert out["steps_done"] >= 1 and math.isfinite(out["log"][-1]["loss"])
    print("ok")
