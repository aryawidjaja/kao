"""Causal AURA-1.3B audio features from streamed Mimi codebook-0 tokens (one 80 ms token at a time).

AURA computes features for a whole file (aura/audio.py:23-30, 52-64): dequantised codebook 0 at 12.5 Hz
(mimi.decode_latent), linearly resampled to 25 Hz with align_corners=True over the WHOLE clip, then sampled at the
video rate (frame i -> 25 Hz index round(i*25/16)). align_corners over the whole clip makes every position depend
on the clip length, so it cannot run live. Here the 25 Hz feature j is the linear interpolation at 12.5 Hz position
j/2 (exactly half-way for odd j), so chunk r needs Mimi frames up to ceil(round((16r+15)*25/16)/2): at most one
80 ms frame beyond the chunk's own audio. decode_latent is a per-frame lookup + projection (moshi vq.py:281-287),
so per-token decoding equals batch decoding.

measure(): compares these causal features with AURA's offline features on the same tokens (per chunk rel L1, max
abs) and reports the stream-start latency structure (Mimi frames needed per chunk).
"""

import math

import torch

FEATURE_RATE = 25.0
MIMI_RATE = 12.5


class TokenFeatures:
    def __init__(self, mimi, fps=16, frames_per_chunk=16, device="cuda"):
        self.mimi, self.fps, self.fpc, self.device = mimi, fps, frames_per_chunk, device
        self.latents = []  # list of [512] tensors at 12.5 Hz

    @torch.no_grad()
    def push(self, tokens):
        """tokens: 1-D LongTensor of codebook-0 tokens (any length)."""
        t = torch.as_tensor(tokens, device=self.device).view(1, 1, -1)
        lat = self.mimi.decode_latent(t)[0].float()  # [512, k]
        self.latents.extend(lat.unbind(dim=1))

    def frames_needed(self, r):
        """12.5 Hz frames needed before chunk r can be built."""
        j_max = round((self.fpc * r + self.fpc - 1) * FEATURE_RATE / self.fps)
        return math.ceil(j_max / 2) + 1

    def ready(self, r):
        return len(self.latents) >= self.frames_needed(r)

    def chunk(self, r):
        """[1, 1, 512, frames_per_chunk] bf16 features of chunk r (AURA's encode_audio input layout)."""
        cols = []
        for i in range(self.fpc * r, self.fpc * (r + 1)):
            p = round(i * FEATURE_RATE / self.fps) / 2.0
            lo, w = int(math.floor(p)), p - math.floor(p)
            hi = min(lo + 1, len(self.latents) - 1)
            cols.append((1 - w) * self.latents[lo] + w * self.latents[hi])
        return torch.stack(cols, dim=1)[None, None].to(torch.bfloat16)


def measure(aura, codes0, n_chunks):
    """Causal per-token features vs AURA's offline features for the same codebook-0 tokens."""
    from aura.audio import to_video_rate

    mimi = aura.audio_features.model
    with torch.no_grad():
        lat = mimi.decode_latent(codes0.view(1, 1, -1).to(aura.device)).transpose(1, 2)  # [1, T, 512]
        n = int(lat.shape[1] / MIMI_RATE * FEATURE_RATE)
        feat = torch.nn.functional.interpolate(lat.transpose(1, 2), size=n, mode="linear", align_corners=True)
        offline, _ = to_video_rate(feat.transpose(1, 2).float(), aura.cfg.fps, 16)
    tf = TokenFeatures(mimi, aura.cfg.fps, 16, aura.device)
    tf.push(codes0)
    rows = []
    for r in range(n_chunks):
        a = offline[..., 16 * r:16 * (r + 1)].float()
        b = tf.chunk(r).float()
        rows.append({"chunk": r, "rel_l1": float((a - b).abs().sum() / a.abs().sum()),
                     "max_abs": float((a - b).abs().max()), "mimi_frames_needed": tf.frames_needed(r),
                     "audio_needed_s": tf.frames_needed(r) / MIMI_RATE, "chunk_end_s": (r + 1) * 16 / aura.cfg.fps})
    return rows


if __name__ == "__main__":
    class FakeMimi:  # decode_latent stand-in: token -> one-hot-ish vector, enough to check the indexing
        def decode_latent(self, t):
            return torch.nn.functional.one_hot(t[0, 0] % 512, 512).float().T[None]

    tf = TokenFeatures(FakeMimi(), device="cpu")
    tf.push(torch.arange(40))
    assert tf.frames_needed(0) == 1 + math.ceil(round(15 * 25 / 16) / 2)  # 25 Hz j=23 -> 12.5 Hz frame 12 -> 13
    assert tf.ready(0) and tf.chunk(0).shape == (1, 1, 512, 16)
    c = tf.chunk(0).float()[0, 0]
    assert torch.allclose(c[:, 0], tf.latents[0])  # video frame 0 -> 25 Hz j=0 -> 12.5 Hz frame 0 exactly
    print("frames needed per chunk 0..3:", [tf.frames_needed(r) for r in range(4)])
    print("ok")
