"""Runtime patches for AURA-1.3B, one change each, so the optimisation ladder can apply them one at a time.

AURA's code is Snap Inc. Non-Commercial licensed and is pip-installed unchanged; these patches replace or wrap its
functions at runtime. Each patch documents the exact AURA behaviour it changes (file:line @ 10c885c8e) and whether
it is meant to be numerically identical (checked by bench/quality_pair.py) or an approximation (quality measured).

Usage:
  from aura_patches import apply
  applied = apply(aura, ["bf16_linear", "rope_fp32"])
"""

import torch
import torch.nn as nn


def bf16_linear(aura):
    """Store the Linear weights of the 30 blocks and the audio injector in bf16 once.

    AURA keeps the checkpoint FP32 (pipeline.py:58-64) and runs these Linears under bf16 autocast with
    requires_grad False, so autocast re-casts every weight on every call (torch autocast_mode.cpp:124-127).
    Autocast casts with round-to-nearest, as .to(bfloat16) does, so the GEMM inputs are bit-identical: intended
    EXACT. Linears that run inside AURA's explicit float32 autocast regions (Head, time embeddings, the audio
    MotionEncoder: model.py:177-180, 237-242, 326-328) are left in FP32 on purpose.
    """
    n = 0
    for root in (aura.model.blocks, aura.model.audio_injector):
        for m in root.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = m.weight.data.to(torch.bfloat16)
                if m.bias is not None:
                    m.bias.data = m.bias.data.to(torch.bfloat16)
                n += 1
    torch.cuda.empty_cache()
    return {"linears_bf16": n}


def rope_fp32(aura):
    """Rotate q/k in float32 instead of float64 (model.py:57-65). APPROXIMATE: inputs are bf16 and the output is
    cast back to bf16, so fp32 should round to the same bf16 values almost everywhere; measured, not assumed."""
    import aura.model as am

    def rope_apply_fp32(x, freqs):
        b, s, n, d = x.shape
        x2 = x.float().reshape(b, s, n, d // 2, 2)
        f = torch.view_as_real(freqs.to(torch.complex64))
        fr, fi = f[..., 0], f[..., 1]
        xr, xi = x2[..., 0], x2[..., 1]
        return torch.stack([xr * fr - xi * fi, xr * fi + xi * fr], dim=-1).reshape(b, s, n, d).to(x.dtype)

    am.rope_apply = torch.autocast("cuda", enabled=False)(rope_apply_fp32)
    return {"rope": "fp32"}


def sage_attention(aura, pv_accum="fp32+fp32"):
    """Replace the self-attention SDPA call (model.py:18-21, used at model.py:157) with SageAttention2 8+8
    (INT8 QK, FP8 PV) on sm_89. APPROXIMATE: quality measured. Cross-attention to text/audio keeps SDPA."""
    import aura.model as am

    hopper = torch.cuda.get_device_capability() >= (9, 0)
    if hopper:  # Sage 2.2.0's sm_90 kernel returns wrong values at every shape (results/sage_sm90_repro.json): the
        # face turned to NaN / grey noise after chunk 0 on H100 (results/diag_20261202_0007). Refuse instead.
        raise RuntimeError("sage_attention is wrong on H100 (sm90 kernel, results/sage_sm90_repro.json); use "
                           "cudnn_attention or no attention patch")
    from sageattention import sageattn_qk_int8_pv_fp8_cuda as sage

    sdpa = am.attention

    def attention(q, k, v):
        if k.shape[1] < 4096:  # small cross-attention calls stay on SDPA
            return sdpa(q, k, v)
        q, k, v = (u.to(torch.bfloat16).contiguous() for u in (q, k, v))
        return sage(q, k, v, tensor_layout="NHD", is_causal=False, pv_accum_dtype=pv_accum)

    am.attention = attention
    return {"attention": f"sage2 int8qk fp8pv {pv_accum} (self-attn only)"}


def cudnn_attention(aura):
    """Self-attention through PyTorch's cuDNN SDPA backend instead of FlashAttention (torch.nn.attention.sdpa_kernel).
    Same bf16 math, another kernel and summation order: EXACT up to rounding, checked against the default on the same
    inputs. Aimed at H100, where Sage's sm_90 kernel is wrong and SDPA is the attention path."""
    import aura.model as am
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sdpa = am.attention

    def attention(q, k, v):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            return sdpa(q, k, v)

    am.attention = attention
    return {"attention": "SDPA cuDNN backend (fallback flash)"}


def kv_advance_copy(aura):
    """KV cache roll without the temporary clone (kv_cache.py:51-58 clones one block per tensor before copying).
    With 3 slots the source (slot 2) and destination (slot 1) do not overlap, so copy_ is safe. EXACT."""
    import aura.kv_cache as kc

    def advance(self):
        self.block_idx += 1
        if self.block_idx >= self.num_slots:
            b = self.block_tokens
            assert self.num_slots == 3, "non-overlap argument holds for 3 slots"
            for t in self.k + self.v:
                t[:, b : 2 * b].copy_(t[:, 2 * b :])

    kc.KVCache.advance = torch.no_grad()(advance)
    return {"kv_advance": "copy_ without clone"}


def cudnn_benchmark(aura):
    """Let cuDNN time its convolution algorithms (torch.backends.cudnn.benchmark=True; default False). Targets the
    Wan VAE causal conv3d decode, which the L40S profile shows at ~1.04 s/chunk. Shapes repeat every chunk, so the
    search runs once. APPROXIMATE in principle (another algorithm may sum in another order): measured."""
    torch.backends.cudnn.benchmark = True
    return {"cudnn_benchmark": True}


def vae_group1(aura):
    """Decode one latent frame per VAE decoder call (upstream Wan's per-frame loop) instead of AURA's groups of 4
    (configs.py:57 vae_decode_group=4, used at pipeline.py:92-99). The decoder is causal with a 2-frame feature
    cache, so the math is the same; kernels see smaller shapes, so bit equality is not guaranteed: measured.
    Motivation: VAE decode peaks at 12.74 GiB per chunk at 576x576 (results/vae_l40s.json), which breaks the L4."""
    aura.cfg.vae_decode_group = 1
    return {"vae_decode_group": 1}


def vae_channels_last(aura):
    """Run the VAE decoder in channels_last_3d end to end: Conv3d weights and the decoder input. cuDNN otherwise
    converts every activation NCDHW<->NDHWC around each conv (nchwToNhwc 88 ms + nhwcToNchw 41 ms per chunk on L40S,
    results/vae_l40s_eager_prof.json). Same math; conv algorithm may differ: measured."""
    dec = aura.vae.model.decoder
    for m in dec.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last_3d)
    orig = dec.forward

    def forward(x, *args, **kwargs):
        return orig(x.contiguous(memory_format=torch.channels_last_3d), *args, **kwargs)

    dec.forward = forward
    return {"vae_memory_format": "channels_last_3d"}


def vae_bf16(aura):
    """Store all VAE parameters in bf16. AURA's Wan2.1 VAE keeps FP32 parameters under bf16 autocast
    (aura/wan/vae2_1.py:646); RMS_norm multiplies by an FP32 gamma (vae2_1.py:52-55), so every normalised activation
    map becomes FP32 at full resolution and is cast back to bf16 by the next conv. APPROXIMATE (norm scale and bias
    in bf16): measured."""
    aura.vae.model.to(torch.bfloat16)
    return {"vae_params": "bf16"}


def vae_fuse_norm_silu(aura):
    """VAE RMS_norm that keeps the activation dtype, fused with the SiLU that follows it.

    Under CUDA autocast `norm` runs in FP32, so AURA's RMS_norm (F.normalize(x) * scale * gamma + bias,
    vae2_1.py:52-55) returns FP32 at full resolution even for bf16 input; SiLU, the causal-conv cache and the cat then
    run in FP32 and the next conv casts back to bf16 (the FP32 elementwise kernels in results/vae_l40s_ladder2.json).
    This patch computes the same expression in FP32 inside one compiled kernel and returns the input dtype; where an
    RMS_norm is followed by SiLU in a Sequential, SiLU is fused in and the SiLU module becomes Identity. The next conv
    rounds to bf16 anyway, so values reaching every conv are intended identical: measured, not assumed.
    """
    import torch.nn.functional as F
    from aura.wan import vae2_1 as v

    @torch.autocast("cuda", enabled=False)
    def norm_act(x, gamma, bias, scale: float, dim: int, silu: bool):
        y = F.normalize(x.float(), dim=dim) * scale * gamma.float() + (bias.float() if torch.is_tensor(bias) else bias)
        return (F.silu(y) if silu else y).to(x.dtype)

    _raise_recompile_limit()
    fused = torch.compile(norm_act, dynamic=True)

    class NormAct(nn.Module):
        def __init__(self, norm, silu):
            super().__init__()
            self.norm, self.silu = norm, silu

        def forward(self, x):
            n = self.norm
            return fused(x, n.gamma, n.bias, float(n.scale), 1 if n.channel_first else -1, self.silu)

    fused_silu = plain = 0
    for seq in aura.vae.model.decoder.modules():
        if isinstance(seq, nn.Sequential):
            kids = list(seq)
            for i, k in enumerate(kids):
                if isinstance(k, v.RMS_norm):
                    with_silu = i + 1 < len(kids) and isinstance(kids[i + 1], nn.SiLU)
                    seq[i] = NormAct(k, with_silu)
                    if with_silu:
                        seq[i + 1] = nn.Identity()
                        fused_silu += 1
                    else:
                        plain += 1
    return {"vae_norm_fused_with_silu": fused_silu, "vae_norm_dtype_preserving": plain}


def vae_upsample_bf16(aura):
    """Run the VAE's nearest-exact Upsample in bf16. aura/wan/vae2_1.py:58-64 casts every input to FP32 ("Fix bfloat16
    support for nearest neighbor interpolation") and back. Nearest interpolation only copies values and bf16->fp32->bf16
    is lossless, so the output is intended bit-identical, if torch supports bf16 nearest-exact on CUDA (it raises
    otherwise). EXACT: measured."""
    from aura.wan import vae2_1 as v

    def forward(self, x):
        return nn.Upsample.forward(self, x)

    v.Upsample.forward = forward
    return {"vae_upsample": "native dtype"}


def vae_compile_blocks(aura):
    """torch.compile each ResidualBlock, Resample and AttentionBlock of the decoder (not the whole decoder: the causal
    feature cache is a Python list threaded through calls, vae2_1.py:102-220). Within a chunk each block always sees
    the same cache index, so after warm-up the guards are stable. Fuses the norm/SiLU/add/cat elementwise traffic
    the profile shows (results/vae_l40s_ladder.json). Approximately the same math (fusion reorders float ops): measured."""
    from aura.wan import vae2_1 as v

    _raise_recompile_limit()
    n = 0
    for m in aura.vae.model.decoder.modules():
        if isinstance(m, (v.ResidualBlock, v.Resample, v.AttentionBlock)):
            m.forward = torch.compile(m.forward, dynamic=False)
            n += 1
    return {"vae_compiled_blocks": n}


class FP8Linear(nn.Module):
    """W8A8 FP8 (e4m3) linear: weight rowwise-scaled once (per output channel), activation rowwise-scaled per token
    at call time, torch._scaled_mm with bf16 output (sm_89 rowwise kernel requires bf16 out; docs/research/
    ada_kernels.md item 8: aten Blas.cpp, RowwiseScaledMM.cu). APPROXIMATE: measured."""

    E4M3_MAX = 448.0

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        scale = (w.abs().amax(dim=1, keepdim=True) / self.E4M3_MAX).clamp(min=1e-12)  # [N, 1]
        # row-major [N, K]; passed as .t() -> [K, N] column-major, the layout _scaled_mm requires for mat2
        self.register_buffer("w_fp8", (w / scale).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("w_scale", scale.t().contiguous())  # [1, N]
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.to(torch.bfloat16), requires_grad=False)
        self.out_features = lin.out_features

    def forward(self, x):
        shape = x.shape
        a = x.reshape(-1, shape[-1]).to(torch.bfloat16)
        a_scale = (a.float().abs().amax(dim=1, keepdim=True) / self.E4M3_MAX).clamp(min=1e-12)  # [M, 1]
        a_fp8 = (a.float() / a_scale).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(a_fp8, self.w_fp8.t(), scale_a=a_scale, scale_b=self.w_scale,
                               bias=self.bias, out_dtype=torch.bfloat16)
        return out.reshape(*shape[:-1], self.out_features)


def fp8_linear(aura):
    """Replace the Linears of the 30 DiT blocks (self-attn q/k/v/o, cross-attn q/k/v/o, FFN) with FP8Linear.
    Audio injector, embeddings and head stay as they are. APPROXIMATE: measured with bench/quality_pair.py."""
    n = 0
    for block in aura.model.blocks:
        for name, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = block.get_submodule(name.rsplit(".", 1)[0]) if "." in name else block
                setattr(parent, name.rsplit(".", 1)[-1], FP8Linear(mod))
                n += 1
    torch.cuda.empty_cache()
    return {"fp8_linears": n}


def _steps(aura, steps):
    """Use a subset of the 4 timesteps the student was trained on (configs.py:46: 1000, 745, 498, 255). Keeping 255
    last keeps the KV cache at the noise level the student was trained to read (paper Sec. 3.2), so only the number
    of predict-and-renoise rounds changes. APPROXIMATE (fewer steps = blurrier per AURA-5B's Table 3): measured."""
    assert set(steps) <= {1000, 745, 498, 255} and steps[-1] == 255 and steps[0] == 1000
    aura.cfg.denoising_steps = tuple(steps)
    return {"denoising_steps": list(steps)}


def steps3(aura):
    return _steps(aura, (1000, 498, 255))


def steps2(aura):
    return _steps(aura, (1000, 255))


def _chunk(aura, latent_frames, window):
    """Smaller chunks at INFERENCE time (AURA was trained with 4 latent frames per chunk, kv_window 2:
    configs.py:44-45). latent_frames per chunk (video frames = 4x), window = cached blocks besides the anchor, the
    current one included (kv_cache.py:9-12). The RoPE re-indexing bound follows the block size
    (pipeline.py:135: segment_frames // frames_per_block - 1). OFF-DISTRIBUTION: quality measured, not assumed."""
    aura.cfg.frames_per_block = latent_frames
    aura.cfg.kv_window = window
    return {"latent_frames_per_chunk": latent_frames, "kv_window": window,
            "video_frames_per_chunk": 4 * latent_frames}


def fpb2w2(aura):
    return _chunk(aura, 2, 2)


def fpb2w3(aura):
    return _chunk(aura, 2, 3)


def fpb1w4(aura):
    return _chunk(aura, 1, 4)


def fpb1w8(aura):
    return _chunk(aura, 1, 8)


def _raise_recompile_limit(n=128):
    """The VAE has ~30 norms / 14 residual blocks sharing one code object with different shapes and constants;
    TorchDynamo's default recompile limit (8 per code object) silently falls back to eager beyond that (seen as
    remaining FP32 kernels in results/vae_l40s_ladder3.json)."""
    import torch._dynamo.config as dc

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), n))
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 8 * n))


PATCHES = {
    "fpb2w2": fpb2w2,
    "fpb2w3": fpb2w3,
    "fpb1w4": fpb1w4,
    "fpb1w8": fpb1w8,
    "steps3": steps3,
    "steps2": steps2,
    "fp8_linear": fp8_linear,
    "vae_upsample_bf16": vae_upsample_bf16,
    "vae_compile_blocks": vae_compile_blocks,
    "vae_channels_last": vae_channels_last,
    "vae_bf16": vae_bf16,
    "vae_fuse_norm_silu": vae_fuse_norm_silu,
    "vae_group1": vae_group1,
    "bf16_linear": bf16_linear,
    "rope_fp32": rope_fp32,
    "sage_attention": sage_attention,
    "cudnn_attention": cudnn_attention,
    "kv_advance_copy": kv_advance_copy,
    "cudnn_benchmark": cudnn_benchmark,
}


def apply(aura, names):
    info = {}
    for name in names:
        if not name:
            continue
        assert name in PATCHES, f"unknown patch {name}; known: {sorted(PATCHES)}"
        info[name] = PATCHES[name](aura)
    return info


if __name__ == "__main__":
    # CPU self-check of the fp32 RoPE against a float64 reference on random data (no AURA weights needed).
    torch.manual_seed(0)
    b, s, n, d = 1, 64, 2, 16
    x = torch.randn(b, s, n, d).to(torch.bfloat16)
    ang = torch.rand(1, s, 1, d // 2, dtype=torch.float64) * 6.28
    freqs = torch.polar(torch.ones_like(ang), ang)
    x2 = x.double().reshape(b, s, n, d // 2, 2)
    f = torch.view_as_real(freqs)
    ref = torch.stack([x2[..., 0] * f[..., 0] - x2[..., 1] * f[..., 1], x2[..., 0] * f[..., 1] + x2[..., 1] * f[..., 0]],
                      -1).reshape(b, s, n, d).to(torch.bfloat16)
    x3 = x.float().reshape(b, s, n, d // 2, 2)
    g = torch.view_as_real(freqs.to(torch.complex64))
    out = torch.stack([x3[..., 0] * g[..., 0] - x3[..., 1] * g[..., 1], x3[..., 0] * g[..., 1] + x3[..., 1] * g[..., 0]],
                      -1).reshape(b, s, n, d).to(torch.bfloat16)
    mism = (out != ref).float().mean().item()
    print(f"fp32 vs fp64 rope: {mism:.4%} of bf16 outputs differ")
    assert mism < 0.02, "fp32 RoPE should round to the same bf16 value almost everywhere"
    assert set(PATCHES) == {"fpb2w2", "fpb2w3", "fpb1w4", "fpb1w8", "steps3", "steps2", "fp8_linear", "vae_upsample_bf16", "vae_compile_blocks", "vae_channels_last", "vae_bf16", "vae_fuse_norm_silu", "vae_group1", "bf16_linear",
                            "rope_fp32", "sage_attention", "kv_advance_copy", "cudnn_benchmark"}
    print("ok")
