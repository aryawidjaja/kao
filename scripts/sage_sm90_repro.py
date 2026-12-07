"""Smallest reproduction of the H100 face failure (results/diag_20261202_0007 vs _0013): SageAttention 2.2.0 kernels
on random tensors at AURA-1.3B's self-attention shapes, compared with exact attention (fp32 SDPA), on one H100.

Shapes: 12 heads x 128 dims (Wan2.1-1.3B: dim 1536), 1,296 tokens per latent frame at 576x576 (36 x 36 patches).
With 0.5 s chunks (fpb2w2) a chunk's queries are 2 latents + the reference frame = 3,888 tokens; its keys are those
plus the KV cache (sink + past chunks). Chunk 0 (keys == queries) rendered correctly on H100 with Sage; later chunks
(keys longer than queries) came out NaN or grey noise. Hypothesis: the sm90 kernel fails when kv_len != q_len.

Each kernel the build provides is tried on q_len in {2592, 3888} x kv_len in {q_len, q_len + 1296, ..., 7776}, and
on the real input statistics' order of magnitude (randn, scaled like post-RMSNorm q/k). Reports NaN count, relative
error vs fp32 SDPA (and the bf16 SDPA error as the floor), and time per call (CUDA events, 20 reps after 5 warm-ups).

    KAO_BIG_GPU_OK=1 .venv/bin/modal run scripts/sage_sm90_repro.py --out results/sage_sm90_repro.json
"""
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
AURA_COMMIT = "10c885c8e4c51629d119a8b0345657b0eff4e866"
# KAO_SAGE_REF: git ref to build. v2.2.0 (the tag kao used) has the sm90 accuracy bug; upstream issue
# thu-ml/SageAttention#288, maintainer comment 2025-12-11 "Issue resolved! Please update to the latest code".
SAGE_TAG, SAGE_ARCH = os.environ.get("KAO_SAGE_REF", "v2.2.0"), "9.0"
assert os.environ.get("KAO_BIG_GPU_OK") == "1" or not modal.is_local(), "H100 needs KAO_BIG_GPU_OK=1 (owner approval)"

# the same layers as bench/modal_sage.py with KAO_SAGE_ARCH=9.0 (and app/modal_app.py on H100), so Modal reuses them
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "triton", "packaging", "wheel", "setuptools", "ninja")
    .pip_install(f"git+https://github.com/kyutai-labs/aura@{AURA_COMMIT}", "soundfile")
    .run_commands(
        f"git clone https://github.com/thu-ml/SageAttention.git /opt/sage && git -C /opt/sage checkout {SAGE_TAG}",
        f"cd /opt/sage && git rev-parse HEAD && TORCH_CUDA_ARCH_LIST={SAGE_ARCH} MAX_JOBS=8 "
        "pip install . --no-build-isolation",
    )
)
app = modal.App("kao-sage-repro", image=image)


@app.function(gpu="H100", timeout=15 * 60)
def repro():
    try:
        return _repro()
    except Exception:  # noqa: BLE001  (return text: a pickled torch exception cannot be read on the Mac)
        import traceback
        return {"error": traceback.format_exc()[-3000:]}


def _repro():
    import torch
    import torch.nn.functional as F
    import sageattention as sa

    torch.manual_seed(0)
    H, D, TOK = 12, 128, 1296
    kernels = {}
    for name in ("sageattn_qk_int8_pv_fp8_cuda_sm90", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp8_cuda",
                 "sageattn_qk_int8_pv_fp16_triton", "sageattn"):
        if hasattr(sa, name):
            kernels[name] = getattr(sa, name)

    def call(name, q, k, v):
        f = kernels[name]
        if name == "sageattn_qk_int8_pv_fp8_cuda_sm90":
            return f(q, k, v, tensor_layout="NHD", is_causal=False, pv_accum_dtype="fp32+fp32")
        if name == "sageattn_qk_int8_pv_fp16_cuda":
            return f(q, k, v, tensor_layout="NHD", is_causal=False, pv_accum_dtype="fp32")
        if name == "sageattn_qk_int8_pv_fp8_cuda":
            return f(q, k, v, tensor_layout="NHD", is_causal=False, pv_accum_dtype="fp32+fp32")
        return f(q, k, v, tensor_layout="NHD", is_causal=False)

    def sdpa(q, k, v, dtype):  # NHD -> HND for torch
        o = F.scaled_dot_product_attention(*(u.to(dtype).transpose(1, 2) for u in (q, k, v)))
        return o.transpose(1, 2)

    def timed(fn, reps=20):
        for _ in range(5):
            fn()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / reps

    # sm90 kernel: both tensor layouts, and output magnitude vs the exact result
    diag = {}
    if "sageattn_qk_int8_pv_fp8_cuda_sm90" in kernels:
        q = torch.randn(1, 3 * TOK, H, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 5 * TOK, H, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 5 * TOK, H, D, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        o = kernels["sageattn_qk_int8_pv_fp8_cuda_sm90"](q, k, v, tensor_layout="NHD", is_causal=False,
                                                         pv_accum_dtype="fp32+fp32")
        torch.cuda.synchronize()  # a failed launch would raise at the next checked CUDA call
        ref = sdpa(q, k, v, torch.float32)
        qh, kh, vh = (u.transpose(1, 2).contiguous() for u in (q, k, v))
        oh = kernels["sageattn_qk_int8_pv_fp8_cuda_sm90"](qh, kh, vh, tensor_layout="HND", is_causal=False,
                                                          pv_accum_dtype="fp32+fp32").transpose(1, 2)
        e = lambda x: float((torch.nan_to_num(x.float()) - ref).norm() / ref.norm())  # noqa: E731
        # hypothesis from the output size (~0.80 = E|N(0,1)|: one value row, not an average): the 1/sqrt(d) scale is
        # not applied. Compare with exact attention at scale 1.0, and at scale 1/d (applied twice)
        def sd(scale):
            return F.scaled_dot_product_attention(*(u.float().transpose(1, 2) for u in (q, k, v)), scale=scale).transpose(1, 2)
        diag_scale = {f"rel_err_vs_exact_scale_{n}": round(float((torch.nan_to_num(o.float()) - sd(sc)).norm() / sd(sc).norm()), 5)
                      for n, sc in (("1", 1.0), ("1_over_d", 1.0 / D), ("1_over_sqrt_d", D ** -0.5))}
        diag = {**diag_scale, "rel_err_NHD": round(e(o), 5), "rel_err_HND": round(e(oh), 5),
                "out_abs_mean": round(float(o.float().abs().nan_to_num().mean()), 5),
                "ref_abs_mean": round(float(ref.abs().mean()), 5),
                "device_capability": list(torch.cuda.get_device_capability())}
        print("DIAG", json.dumps(diag), flush=True)
    rows = []
    for q_len in (2 * TOK, 3 * TOK):
        for kv_len in sorted({q_len, q_len + TOK, q_len + 2 * TOK, 4 * TOK, 5 * TOK, 6 * TOK}):
            if kv_len < q_len:
                continue
            q = torch.randn(1, q_len, H, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(1, kv_len, H, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(1, kv_len, H, D, device="cuda", dtype=torch.bfloat16)
            ref = sdpa(q, k, v, torch.float32)
            bf = sdpa(q, k, v, torch.bfloat16).float()
            floor = float((bf - ref).norm() / ref.norm())
            row = {"q_len": q_len, "kv_len": kv_len, "kv_minus_q": kv_len - q_len, "kv_mod_128": kv_len % 128,
                   "sdpa_bf16_rel_err": round(floor, 5),
                   "sdpa_bf16_ms": round(timed(lambda: sdpa(q, k, v, torch.bfloat16)), 3), "kernels": {}}
            for name in kernels:
                try:
                    o = call(name, q, k, v).float()
                    nan = int(torch.isnan(o).sum())
                    err = float((torch.nan_to_num(o) - ref).norm() / ref.norm())
                    row["kernels"][name] = {"nan": nan, "rel_err": round(err, 5),
                                            "ms": round(timed(lambda: call(name, q, k, v)), 3)}
                except Exception as e:  # noqa: BLE001
                    row["kernels"][name] = {"error": repr(e)[:200]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    sage_commit = subprocess.run(["git", "-C", "/opt/sage", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"rows": rows, "sm90_launch_check": diag, "kernels_available": list(kernels), "gpu": smi, "torch": str(torch.__version__),
            "sageattention": str(getattr(sa, "__version__", SAGE_TAG)), "sage_commit": sage_commit,
            "sage_arch_built": SAGE_ARCH}


@app.local_entrypoint()
def main(out: str = ""):
    r = repro.remote()
    if "error" in r:
        raise SystemExit("remote error:\n" + r["error"])
    git = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    r["metadata"] = {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                     "machine": "Modal H100", "kao_git": git, "seed": 0,
                     "command": f"KAO_SAGE_REF={SAGE_TAG} KAO_BIG_GPU_OK=1 modal run scripts/sage_sm90_repro.py" + (f" --out {out}" if out else ""),
                     "shapes": "NHD, 12 heads x 128 dims, 1296 tokens per latent (576x576), random normal inputs"}
    if out:
        Path(ROOT / out).write_text(json.dumps(r, indent=1))
        print("wrote", out)
    assert r["rows"], "no rows"
    print("ok")
