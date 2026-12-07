"""AvatarForcing (arXiv 2603.14331, KlingAIResearch/AvatarForcing) on kao's inputs: streaming speed and quality.

Runs inside the kao-avatarforcing Modal image (bench/avatarforcing_modal.py). AvatarForcing's code is imported from its
pinned checkout and driven through its own `AvatarForcingInferencePipeline.inference_avatar_forcing`; nothing of it
is copied here (its LICENSE.txt allows academic use only). kao only wraps the generator's forward to time it:

  * The released loop (pipeline/avatar_forcing_inference.py:354-452) does, per window step, one DiT forward over the
    whole window (L = 4 blocks of B = 4 latent frames at noise levels 200/400/800/1000 after warping, i.e. N = 1 pass)
    and one more forward that writes the leftmost (now clean) block into the KV cache (`updating_cache=True`).
    From window 3 on, that leftmost block is final. The wrapper decodes it right there with the Wan VAE's causal
    cache (`decode_to_pixel(use_cache=True)`, wan/modules/vae.py:571) and copies the frames to the CPU, which is what a
    serial streaming server would do. The released code decodes the whole video once at the end instead; a
    self-check compares both decodes.
  * Paced mode: the window step may start only once the audio it conditions on has "arrived" in real time. Window
    [s, e) (latent frames) uses audio features 1 + 4(s-1) .. 1 + 4(e-1) (utils/inject.py:3-7), i.e. audio up to
    4(e-1)/25 s. Streaming audio mode replaces the offline whole-clip wav2vec2 features (utils/dataset.py:414-437)
    with features computed inside the step from only the audio received so far (a left context window), so their
    cost is in the step time.
  * Resolution: the released code hard-codes 1,560 tokens per latent frame (832x480; causal_model.py:78,
    avatar_forcing_inference.py:97,592). Any other size needs those constants set to the real token count; `--tokens
    released` keeps 1,560 to show what the released code does on a square input.

Commands (from the kao root, inside the container):
  python bench/avatarforcing_bench.py example --tag example
  python bench/avatarforcing_bench.py speed --res 576 --tag speed_576
  python bench/avatarforcing_bench.py quality --res 576 --audio-mode offline --tag q576
  python bench/avatarforcing_bench.py aura_metrics --tag aura_metrics
"""

import argparse
import importlib.metadata as md
import json
import math
import os
import subprocess
import sys
import time
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

KAO = os.environ.get("KAO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AF_DIR = os.environ.get("KAO_AF_DIR", "/opt/AvatarForcing")
sys.path.insert(0, os.path.join(KAO, "bench"))
from aura_bench import BUFFERS_S, Telemetry, pct, schedule  # noqa: E402  (numpy/torch only at import)

FPS = 25
B_LAT = 4          # latent frames per block (configs/avatarforcing.yaml: num_frame_per_block)
VIDEO_PER_LAT = 4  # Wan2.1 VAE temporal stride: latent k >= 1 -> 4 video frames
SR = 16000
SAMPLES_PER_FRAME = SR // FPS  # 640, utils/dataset.py:423 int(16000 / fps)
PROMPT = ("A person faces the camera and speaks in a composed, even rhythm; lip shapes are clearly articulated, with "
          "natural blinks and small head movements. The camera is static in a mid-close shot. Lighting is soft and "
          "balanced, with consistent skin tone and stable colour temperature.")
WORK = "/work/af_qset"


# ----------------------------------------------------------------------------------------------------- setup

def hf_path(repo, rev_env):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=os.environ.get(rev_env), local_files_only=True)


def link_weights():
    """The released code loads ./wan_models/... and checkpoints/... relative to its own folder."""
    wan = hf_path("Wan-AI/Wan2.1-T2V-1.3B", "__none__")
    w2v = hf_path("facebook/wav2vec2-base-960h", "KAO_W2V_HF_REV")
    af = hf_path("lycui/AvatarForcing", "KAO_AF_HF_REV")
    os.makedirs(f"{AF_DIR}/wan_models", exist_ok=True)
    os.makedirs(f"{AF_DIR}/checkpoints", exist_ok=True)
    for src, dst in ((wan, f"{AF_DIR}/wan_models/Wan2.1-T2V-1.3B"), (w2v, f"{AF_DIR}/wan_models/wav2vec2-base-960h"),
                     (f"{af}/model.pt", f"{AF_DIR}/checkpoints/model.pt")):
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    return {"wan2.1": wan, "wav2vec2": w2v, "avatarforcing": af}


def import_upstream():
    os.chdir(AF_DIR)
    sys.path.insert(0, AF_DIR)
    import peft  # noqa: F401  (import transformers/peft first, so they see decord as absent)
    import transformers.modeling_utils  # noqa: F401
    if "decord" not in sys.modules:  # only the training dataset reads videos with decord (not installed)
        import importlib.machinery
        stub = types.ModuleType("decord")
        stub.__spec__ = importlib.machinery.ModuleSpec("decord", None)
        stub.VideoReader = None
        sys.modules["decord"] = stub


def load_pipeline(device):
    """As inference.py:73-97: merged config, pipeline, LoRA injection, strict load of 'generator', cast to bf16."""
    from omegaconf import OmegaConf
    from pipeline import AvatarForcingInferencePipeline
    from utils.inject import _apply_lora

    config = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load("configs/avatarforcing.yaml"))
    t = time.perf_counter()
    pipe = AvatarForcingInferencePipeline(config, device=device)
    try:
        sd = torch.load("checkpoints/model.pt", map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError:
        sd = torch.load("checkpoints/model.pt", map_location="cpu", weights_only=False)
    ckpt_keys = list(sd.keys())
    pipe.generator.model = _apply_lora(pipe.generator.model, config["models"]["lora"])
    pipe.generator.load_state_dict(sd["generator"])  # strict, like inference.py:95 (no --use_ema in the README)
    n_params = sum(p.numel() for p in pipe.generator.parameters())
    del sd
    pipe = pipe.to(device=device, dtype=torch.bfloat16)
    pipe.eval()
    torch.set_grad_enabled(False)
    return pipe, config, {"checkpoint_keys": ckpt_keys, "generator_params": int(n_params),
                          "load_s": time.perf_counter() - t, "denoise_steps": [int(x) for x in pipe.denoise_steps]}


def set_tokens_per_frame(pipe, n):
    """Make the released constants match the real token count per latent frame (1,560 at 832x480)."""
    pipe.frame_seq_length = n
    for blk in pipe.generator.model.blocks:
        a = blk.self_attn
        a.frame_length, a.block_length, a.max_attention_size = n, 4 * n, 25 * n
    cls_init = type(pipe)._initialize_kv_cache

    def init_kv(batch_size, dtype, device):
        cls_init(pipe, batch_size, dtype, device)  # allocates 1560*7 tokens (avatar_forcing_inference.py:592)
        for c in pipe.kv_cache_clean:
            c["k"] = torch.zeros([batch_size, 7 * n, 12, 128], dtype=dtype, device=device)
            c["v"] = torch.zeros([batch_size, 7 * n, 12, 128], dtype=dtype, device=device)

    pipe._initialize_kv_cache = init_kv
    pipe.kv_cache_clean, pipe.crossattn_cache = None, None


def resize_area16(img, area=480 * 832, div=16):
    """Same rule as inference.py:25-34 (keep ratio, never upscale, multiples of 16), written out for kao."""
    from PIL import Image
    w, h = img.size
    s = min(1.0, math.sqrt(area / (h * w)))
    nh, nw = max(div, int(h * s) // div * div), max(div, int(w * s) // div * div)
    return img if (nw, nh) == (w, h) else img.resize((nw, nh), Image.BILINEAR)


def prepare_image(path, res, out_dir="/tmp/af_inputs"):
    """res '576': the portrait as is (the released resize leaves a 576x576 image unchanged).
    res '832x480': the portrait resized to 480x480 and centred on an 832x480 canvas filled with a blurred, enlarged
    copy of itself, so the model gets its native frame size without cropping the face."""
    from PIL import Image, ImageFilter
    os.makedirs(out_dir, exist_ok=True)
    img = Image.open(path).convert("RGB")
    if res == "832x480":
        bg = img.resize((832, 832), Image.BICUBIC).crop((0, 176, 832, 656)).filter(ImageFilter.GaussianBlur(24))
        bg.paste(img.resize((480, 480), Image.BICUBIC), (176, 0))
        img = bg
    img = resize_area16(img)
    out = f"{out_dir}/{os.path.basename(path).rsplit('.', 1)[0]}_{res}.png"
    img.save(out)
    return out, img.size


class Audio:
    """wav2vec2-base-960h features exactly as utils/dataset.py:404-437 (offline, whole clip up to teacher_len), plus a
    streaming variant: only audio received so far, a left context of `ctx_frames` video frames."""

    def __init__(self, device):
        from transformers import Wav2Vec2FeatureExtractor
        from wan.models.wav2vec import Wav2VecModel
        path = "./wan_models/wav2vec2-base-960h"
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.cpu_enc = Wav2VecModel.from_pretrained(path, local_files_only=True).eval()
        self.cpu_enc.feature_extractor._freeze_parameters()
        self.gpu_enc = Wav2VecModel.from_pretrained(path, local_files_only=True).eval().to(device)
        self.device = device

    @staticmethod
    def load16k(path):
        import soundfile as sf
        import torchaudio
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != SR:
            audio = torchaudio.functional.resample(torch.from_numpy(audio).unsqueeze(0), sr, SR).squeeze(0).numpy()
        return audio

    def _encode(self, enc, audio, seq_len, device):
        iv = np.squeeze(self.fe(audio, sampling_rate=SR).input_values)
        iv = torch.from_numpy(iv).float().unsqueeze(0).to(device)
        hs = enc(iv, seq_len=seq_len, output_hidden_states=True)
        emb = hs.last_hidden_state
        for h in hs.hidden_states:
            emb = torch.cat([emb, h], dim=-1)
        return emb.squeeze(0)  # [seq_len, 10752]

    def offline(self, audio, teacher_len):
        """As released: dataset truncates to teacher_len frames, encodes on the CPU, prepends one zero row."""
        assert math.ceil(len(audio) / SR * FPS) >= teacher_len, "clip shorter than teacher_len (dataset returns None)"
        a = audio[: teacher_len * SAMPLES_PER_FRAME]
        with torch.no_grad():
            emb = self._encode(self.cpu_enc, a, teacher_len, "cpu")
        return torch.cat([torch.zeros_like(emb[:1]), emb], dim=0)  # [teacher_len + 1, 10752]

    def streaming(self, audio, end_frame, ctx_frames):
        """Features for video frames f0 .. end_frame-1 from audio [f0, end_frame) only. Returns (f0, emb)."""
        f0 = max(0, end_frame - ctx_frames)
        with torch.no_grad():
            emb = self._encode(self.gpu_enc, audio[f0 * SAMPLES_PER_FRAME: end_frame * SAMPLES_PER_FRAME],
                               end_frame - f0, self.device)
        return f0, emb


def audio_slice(s, e):
    """Indices into the zero-prepended audio_emb used by latent frames [s, e) (utils/inject.py:3-7)."""
    return (0 if s == 0 else 1 + 4 * (s - 1)), (1 if e <= 1 else 1 + 4 * (e - 1))


# ----------------------------------------------------------------------------------------------- instrument

class Instrument:
    """Wraps pipe.generator.forward. Times each window step with CUDA events, decodes each final block with the VAE's
    causal cache, copies it to the CPU, and (paced) holds each window until its audio has arrived."""

    def __init__(self, pipe, paced=False, stream=None, decode=True):
        self.pipe, self.paced, self.stream, self.decode = pipe, paced, stream, decode
        self.orig = pipe.generator.forward
        self.L = len(pipe.denoise_steps)
        self.t0, self.wi, self.steps, self.frames, self.stream_feats = None, 0, [], [], None
        self.cur = None
        pipe.generator.forward = self.forward
        self.full_decode = None
        self._orig_decode = pipe._decode_video
        pipe._decode_video = self.decode_video

    def detach(self):
        self.pipe.generator.forward = self.orig
        self.pipe._decode_video = self._orig_decode

    def now(self):
        return time.perf_counter() - self.t0

    def _ev(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _stream_audio(self, cond, fs, fe, win=None):
        """Replace the offline audio features of latent frames [fs, fe) with features computed from the audio received
        up to the end of window `win` (the window being stepped; default [fs, fe))."""
        win = win or (fs, fe)
        a_s, a_e = audio_slice(fs, fe)
        st = self.stream
        if self.stream_feats is None or self.stream_feats[0] != win:
            f0, emb = st["audio_obj"].streaming(st["audio"], audio_slice(*win)[1] - 1, st["ctx_frames"])
            self.stream_feats = (win, f0, emb)
        _, f0, emb = self.stream_feats
        rows = []
        if a_s == 0:
            rows.append(torch.zeros_like(emb[:1]))
        lo = max(a_s, 1) - 1
        assert lo >= f0, (lo, f0)
        rows.append(emb[lo - f0: a_e - 1 - f0])
        new = torch.cat(rows, 0).unsqueeze(0).to(cond["audio_emb"].dtype)
        assert new.shape == cond["audio_emb"].shape, (new.shape, cond["audio_emb"].shape)
        if st.get("compare") is not None and win == (fs, fe):
            ref = cond["audio_emb"].float()
            cs = torch.nn.functional.cosine_similarity(new.float()[0], ref[0], dim=-1)
            st["compare"].append({"window": (fs, fe), "cos_mean": float(cs[a_s == 0:].mean()),
                                  "cos_last_block_mean": float(cs[-16:].mean()), "cos_min": float(cs[a_s == 0:].min())})
        out = dict(cond)
        out["audio_emb"] = new
        return out

    def forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache=None, crossattn_cache=None,
                current_start=None, updating_cache=False, **kw):
        call = lambda cond: self.orig(noisy_image_or_video, cond, timestep, kv_cache=kv_cache,  # noqa: E731
                                      crossattn_cache=crossattn_cache, current_start=current_start,
                                      updating_cache=updating_cache, **kw)
        nf = noisy_image_or_video.shape[1]
        fs = current_start // self.pipe.frame_seq_length
        fe = fs + nf
        if self.t0 is None:  # prefill of the reference frame (avatar_forcing_inference.py:219): stream starts now
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()
            return call(conditional_dict)
        if not updating_cache:  # the window forward
            need_s = 4 * (fe - 1) / FPS
            if self.paced:
                wait = self.t0 + need_s - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            self.cur = {"window": self.wi, "frame_s": fs, "frame_e": fe, "window_latents": nf,
                        "audio_needed_s": need_s, "start_s": self.now(), "ev": [self._ev()]}
            if self.stream is not None:
                conditional_dict = self._stream_audio(conditional_dict, fs, fe)
            self.cur["ev"].append(self._ev())
            out = call(conditional_dict)
            self.cur["ev"].append(self._ev())
            return out
        # the cache update closes the window step; its input is the leftmost block's clean prediction
        if self.stream is not None:
            conditional_dict = self._stream_audio(conditional_dict, fs, fe, win=self.stream_feats[0])
        out = call(conditional_dict)
        c = self.cur
        c["ev"].append(self._ev())
        if self.decode and self.wi >= self.L - 1:
            lat = noisy_image_or_video
            if not self.frames:  # first final block: prime the causal VAE cache with the reference frame latent
                self.pipe.vae.model.clear_cache()
                lat = torch.cat([self.first_latent, lat], dim=1)
            px = self.pipe.vae.decode_to_pixel(lat, use_cache=True)[0]  # [T, 3, H, W] in [-1, 1]
            u8 = ((px.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            c["ev"].append(self._ev())
            u8 = u8.cpu()  # synchronises
            c["ready_s"] = self.now()
            c["frames"] = int(u8.shape[0])
            c["block"] = (fs - 1) // B_LAT
            self.frames.append(u8)
        else:
            c["ev"].append(self._ev())
            torch.cuda.synchronize()
            c["ready_s"] = self.now()
            c["frames"] = 0
        ev = c.pop("ev")
        c["audio_feat_ms"] = ev[0].elapsed_time(ev[1])
        c["dit_window_ms"] = ev[1].elapsed_time(ev[2])
        c["dit_cache_update_ms"] = ev[2].elapsed_time(ev[3])
        c["vae_ms"] = ev[3].elapsed_time(ev[4])
        c["step_wall_ms"] = (c["ready_s"] - c["start_s"]) * 1000
        self.steps.append(c)
        self.wi += 1
        return out

    def decode_video(self, latents, profile):
        """Replaces the released end-of-run full decode with the frames already streamed (same [0, 1] range)."""
        video = torch.cat(self.frames, 0).float().div(255.0).unsqueeze(0)
        if self.full_check:
            ref = self._orig_decode(latents, None)[0].float().cpu()
            ref_u8 = (ref * 255.0).round()
            self.full_check_result = {"max_abs_u8": float((video[0] * 255.0 - ref_u8).abs().max()),
                                      "mean_abs_u8": float((video[0] * 255.0 - ref_u8).abs().mean()),
                                      "frames_streamed": int(video.shape[1]), "frames_full": int(ref.shape[0])}
        return video


def generate(pipe, audio_obj, img_path, wav_path, n_lat, seed, device, paced=False, audio_mode="offline",
             ctx_frames=160, compare=False, full_check=False, prompt=PROMPT):
    """One clip through the released inference_avatar_forcing (inference.py:154-182), instrumented."""
    from PIL import Image
    from utils.misc import set_seed
    import torchvision.transforms as T

    img = Image.open(img_path).convert("RGB")
    assert img.size == resize_area16(img).size, "prepare the image first"
    x = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])(img)
    audio = Audio.load16k(wav_path)
    teacher_len = n_lat * 4 + 80  # inference.py:104
    emb = audio_obj.offline(audio, teacher_len)
    set_seed(seed)
    image = x.unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
    initial_latent = pipe.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
    img_lat = initial_latent.permute(0, 2, 1, 3, 4)
    msk = torch.zeros_like(img_lat.repeat(1, 1, n_lat + 20, 1, 1)[:, :1])
    msk[:, :, 1:] = 1
    y = torch.cat([img_lat.repeat(1, 1, n_lat + 20, 1, 1), msk], dim=1)
    h, w = initial_latent.shape[-2:]
    noise = torch.randn((1, n_lat - 1, 16, h, w), device=device, dtype=initial_latent.dtype)
    stream = None
    if audio_mode == "streaming":
        stream = {"audio_obj": audio_obj, "audio": audio, "ctx_frames": ctx_frames, "compare": [] if compare else None}
    ins = Instrument(pipe, paced=paced, stream=stream)
    ins.first_latent, ins.full_check, ins.full_check_result = initial_latent, full_check, None
    try:
        video = pipe.inference_avatar_forcing(noise=noise, text_prompts=[prompt], audio_embeddings=emb.unsqueeze(0),
                                              y=y, initial_latent=initial_latent)
    finally:
        ins.detach()
    frames = (video[0] * 255.0).round().to(torch.uint8)  # [T, 3, H, W]
    return frames, ins, {"teacher_len": teacher_len, "latent_hw": [int(h), int(w)],
                         "stream_compare": stream["compare"] if stream else None}


# ------------------------------------------------------------------------------------------------- metrics

def sharpness_u8(frames_thwc):
    """Mean Laplacian variance of the grey centre crop: the same proxy as bench/quality_set.py:sharpness."""
    x = torch.from_numpy(np.asarray(frames_thwc)).float().mean(dim=-1)  # [T, H, W]
    t, h, w = x.shape
    x = x[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4][:, None]
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    return float(torch.nn.functional.conv2d(x, k).var(dim=(1, 2, 3)).mean())


def temporal_metrics(frames_thwc, boundaries):
    """d[k] = mean |frame k - frame k-1| (grey centre crop, 0-255). Seam ratio = mean d at chunk boundaries / mean d
    elsewhere (1.0 = a chunk boundary looks like any other frame step; > 1 = visible jump)."""
    x = np.asarray(frames_thwc, dtype=np.float32).mean(axis=-1)
    t, h, w = x.shape
    x = x[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    d = np.abs(np.diff(x, axis=0)).mean(axis=(1, 2))  # d[k-1] = step k-1 -> k
    ks = np.arange(1, t)
    bset = set(b for b in boundaries if 1 <= b < t)
    at = np.array([d[k - 1] for k in ks if k in bset])
    off = np.array([d[k - 1] for k in ks if k not in bset])
    return {"mean_adjacent_diff": float(d.mean()), "boundary_diff_mean": float(at.mean()) if len(at) else None,
            "within_diff_mean": float(off.mean()), "seam_ratio": float(at.mean() / off.mean()) if len(at) else None,
            "n_boundaries": int(len(at))}


def read_mp4(path):
    import imageio.v3 as iio
    return iio.imread(path, plugin="pyav")  # [T, H, W, 3] uint8


def write_mp4(path, frames_thwc, wav, fps=FPS):
    """Same encoder settings as bench/aura_bench.py:save_clip (libx264 quality 7, AAC 96k, -shortest)."""
    import imageio
    import imageio_ffmpeg
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".noaudio.mp4"
    with imageio.get_writer(tmp, fps=fps, codec="libx264", quality=7, macro_block_size=1) as w:
        for f in frames_thwc:
            w.append_data(np.ascontiguousarray(f))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp, "-i", wav, "-map",
                    "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", path],
                   check=True)
    os.remove(tmp)


def af_boundaries(n_frames):
    """AvatarForcing output: frame 0 = reference latent, then blocks of 16 frames: a new block starts at 1 + 16b."""
    return [1 + 16 * b for b in range(1, n_frames // 16 + 1)]


def aura_boundaries(n_frames):
    """AURA output: first chunk 13 frames, then 16 per chunk (results/engine_l40s_serial_s2_paced.json chunks)."""
    return [13 + 16 * b for b in range(0, n_frames // 16 + 1)]


def strip_png(path, frames_thwc, idx, height=144, label=None):
    from PIL import Image
    tiles = [Image.fromarray(np.asarray(frames_thwc[i])) for i in idx]
    tiles = [t.resize((max(1, round(t.width * height / t.height)), height), Image.BILINEAR) for t in tiles]
    W = sum(t.width for t in tiles) + 2 * (len(tiles) - 1)
    canvas = Image.new("RGB", (W, height), (255, 255, 255))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path, optimize=True)


def crop_strip_png(path, frames_thwc, idx, box, height=128):
    """Consecutive frames, cropped to `box` (x0, y0, x1, y1), to look at a block boundary up close."""
    fr = [np.asarray(frames_thwc[i])[box[1]:box[3], box[0]:box[2]] for i in idx]
    strip_png(path, fr, list(range(len(fr))), height=height)


# ------------------------------------------------------------------------------------------------- metadata

def metadata(args, extra=None):
    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    import wan.modules.attention as att
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    af_head = subprocess.run(["git", "-C", AF_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    m = {
        "machine": os.environ.get("KAO_MACHINE", "unknown"), "gpu": torch.cuda.get_device_name(0), "nvidia_smi": smi,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": sys.version.split()[0],
        "packages": {p: ver(p) for p in ["flash_attn", "transformers", "diffusers", "peft", "numpy", "torchvision",
                                         "torchaudio", "av", "imageio", "huggingface-hub"]},
        "attention_backend": {"flash_attn_2": bool(att.FLASH_ATTN_2_AVAILABLE),
                              "flash_attn_3": bool(att.FLASH_ATTN_3_AVAILABLE)},
        "avatarforcing_repo": "https://github.com/KlingAIResearch/AvatarForcing", "avatarforcing_commit": af_head,
        "avatarforcing_commit_expected": os.environ.get("KAO_AF_COMMIT"),
        "weights": {"lycui/AvatarForcing": os.environ.get("KAO_AF_HF_REV") + " (model.pt, key 'generator')",
                    "facebook/wav2vec2-base-960h": os.environ.get("KAO_W2V_HF_REV"),
                    "Wan-AI/Wan2.1-T2V-1.3B": "37ec512624d61f7aa208f7ea8140a131f93afc9a (VAE, umT5)"},
        "kao_git": os.environ.get("KAO_GIT", "unknown"),
        "command": " ".join(["python"] + sys.argv),
        "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "fps": FPS, "prompt": PROMPT,
    }
    if extra:
        m.update(extra)
    return m


def save_json(name, obj):
    path = f"{KAO}/results/avatarforcing_{name}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", path, flush=True)
    return path


def summarize_run(ins, video_frames):
    steps = ins.steps
    full = [s for s in steps if s["window_latents"] == 4 * B_LAT]
    emit = [s for s in steps if s["frames"] > 0]
    block_s = B_LAT * VIDEO_PER_LAT / FPS  # 0.64 s of video per emitted block
    intervals = np.diff([s["ready_s"] for s in emit]) * 1000
    # per-frame audio-to-frame delay: frame v (v >= 1) plays audio [v/25, (v+1)/25) in the muxed clip
    per_frame = []
    v = 0
    for s in emit:
        for _ in range(s["frames"]):
            if v >= 1:
                per_frame.append(s["ready_s"] - (v + 1) / FPS)
            v += 1
    out = {
        "window_steps": len(steps), "full_window_steps": len(full), "emitted_blocks": len(emit),
        "video_frames": int(video_frames), "seconds_of_video_per_block": block_s,
        "step_wall_ms_full_windows": pct([s["step_wall_ms"] for s in full]),
        "dit_window_ms_full_windows": pct([s["dit_window_ms"] for s in full]),
        "dit_cache_update_ms_full_windows": pct([s["dit_cache_update_ms"] for s in full]),
        "vae_ms_per_block": pct([s["vae_ms"] for s in emit]),
        "audio_feat_ms_full_windows": pct([s["audio_feat_ms"] for s in full]),
        "emit_interval_ms": pct(intervals),
        "realtime_factor_p50": float(np.percentile([s["step_wall_ms"] for s in full], 50) / (block_s * 1000)),
        "ms_per_video_frame_p50": float(np.percentile([s["step_wall_ms"] for s in full], 50) / (block_s * FPS)),
        "window_audio_complete_to_frames_s": pct([s["ready_s"] - s["audio_needed_s"] for s in emit]),
        "per_frame_audio_to_frame_s": pct(per_frame),
        "first_frame_ready_s": emit[0]["ready_s"] if emit else None,
        "schedule": schedule([{"ready_s": s["ready_s"], "frames": s["frames"]} for s in emit], FPS),
    }
    return out


# ---------------------------------------------------------------------------------------------------- modes

def mode_speed(args, pipe, audio_obj, device, base_meta):
    img, size = prepare_image(f"{KAO}/{args.image}", args.res)
    n_tok = (size[0] // 16) * (size[1] // 16)
    set_tokens_per_frame(pipe, n_tok if args.tokens == "fixed" else 1560)
    wav = f"{KAO}/{args.audio}"
    out = {"tag": args.tag, "resolution": {"width": size[0], "height": size[1]}, "tokens_per_latent_frame": n_tok,
           "tokens_constant_used": pipe.frame_seq_length, "config": vars(args), "runs": {}}
    # warm-up (not timed): a short clip, same resolution
    t = time.perf_counter()
    generate(pipe, audio_obj, img, wav, 17, args.seed, device)
    out["warmup_s"] = time.perf_counter() - t
    for name, paced, amode in (("unpaced_offline_audio", False, "offline"), ("paced_streaming_audio", True, "streaming")):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tel = Telemetry()
        tel.start()
        frames, ins, info = generate(pipe, audio_obj, img, wav, args.latents, args.seed, device, paced=paced,
                                     audio_mode=amode, ctx_frames=args.ctx_frames, compare=(amode == "streaming"))
        tel.stop()
        rows = np.array(tel.rows) if tel.rows else np.zeros((0, 7))
        summ = summarize_run(ins, frames.shape[0])
        summ["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
        summ["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        summ["telemetry"] = {"samples": int(len(rows)),
                             "power_w_p50": float(np.median(rows[:, 1])) if len(rows) else None,
                             "sm_clock_mhz_p50": float(np.median(rows[:, 2])) if len(rows) else None,
                             "util_pct_p50": float(np.median(rows[:, 5])) if len(rows) else None}
        if info["stream_compare"]:
            sc = info["stream_compare"]
            summ["streaming_vs_offline_audio_features"] = {
                "windows": len(sc), "cos_mean": float(np.mean([c["cos_mean"] for c in sc])),
                "cos_last_block_mean": float(np.mean([c["cos_last_block_mean"] for c in sc])),
                "cos_min": float(np.min([c["cos_min"] for c in sc]))}
        out["runs"][name] = {"paced": paced, "audio_mode": amode, "summary": summ, "steps": ins.steps,
                             "info": {k: v for k, v in info.items() if k != "stream_compare"}}
        s = summ
        print(f"[{name}] full-window step p50 {s['step_wall_ms_full_windows']['p50']:.0f} ms "
              f"(DiT {s['dit_window_ms_full_windows']['p50']:.0f} + cache {s['dit_cache_update_ms_full_windows']['p50']:.0f}"
              f" + VAE {s['vae_ms_per_block']['p50']:.0f}) per {s['seconds_of_video_per_block']:.2f} s of video; "
              f"RTF {s['realtime_factor_p50']:.2f}; per-frame delay p50 {s['per_frame_audio_to_frame_s']['p50']:.2f} s; "
              f"peak {s['peak_memory_gib']:.1f} GiB", flush=True)
    out["metadata"] = metadata(args, base_meta)
    save_json(args.tag, out)
    return out


def clip_list(args):
    imgs = args.images.split(",")
    auds = args.audios.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    return [(i, a, s) for i in imgs for a in auds for s in seeds]


def mode_quality(args, pipe, audio_obj, device, base_meta):
    rows = []
    n_tok_set = None
    for k, (img_rel, aud_rel, seed) in enumerate(clip_list(args)):
        img, size = prepare_image(f"{KAO}/{img_rel}", args.res)
        n_tok = (size[0] // 16) * (size[1] // 16)
        want = n_tok if args.tokens == "fixed" else 1560
        if n_tok_set != want:
            set_tokens_per_frame(pipe, want)
            n_tok_set = want
        wav = f"{KAO}/{aud_rel}"
        t = time.perf_counter()
        frames, ins, info = generate(pipe, audio_obj, img, wav, args.latents, seed, device, audio_mode=args.audio_mode,
                                     ctx_frames=args.ctx_frames, full_check=(k == 0))
        wall = time.perf_counter() - t
        thwc = frames.permute(0, 2, 3, 1).numpy()
        stem = f"{os.path.basename(img_rel).rsplit('.', 1)[0]}_{os.path.basename(aud_rel).rsplit('.', 1)[0]}_s{seed}"
        path = f"{WORK}/{args.tag}/{stem}.mp4"
        write_mp4(path, thwc, wav)
        dec = read_mp4(path)
        r = {"clip": stem, "path": path, "frames": int(thwc.shape[0]), "wall_s": wall,
             "resolution": [int(thwc.shape[2]), int(thwc.shape[1])],
             "sharpness_raw_excl_frame0": sharpness_u8(thwc[1:]),
             "sharpness_mp4_excl_frame0": sharpness_u8(dec[1:]),
             "temporal_mp4": temporal_metrics(dec, af_boundaries(dec.shape[0])),
             "full_decode_check": ins.full_check_result}
        rows.append(r)
        print(f"[{stem}] {r['frames']} frames {r['resolution']} sharp {r['sharpness_mp4_excl_frame0']:.1f} "
              f"seam {r['temporal_mp4']['seam_ratio']:.2f} ({wall:.1f} s)", flush=True)
        if stem == args.strip_clip:
            n = dec.shape[0]
            strip_png(f"{KAO}/figures/avatarforcing_{args.tag}_strip.png", dec, np.linspace(1, n - 1, 8).astype(int))
            hh, ww = dec.shape[1:3]
            box = (ww // 2 - hh // 4, hh // 2 - hh // 8, ww // 2 + hh // 4, hh // 2 + 3 * hh // 8)  # lower face
            crop_strip_png(f"{KAO}/figures/avatarforcing_{args.tag}_seam.png", dec, list(range(13, 21)), box)
    out = {"tag": args.tag, "config": vars(args), "tokens_constant_used": n_tok_set,
           "sharpness_note": "mean Laplacian variance of grey centre crop (bench/quality_set.py proxy); AvatarForcing "
                             "frame 0 is the reference image's own latent and is excluded",
           "temporal_note": "seam_ratio = mean |frame k - frame k-1| at block starts (k = 1 + 16b, b >= 1) / elsewhere",
           "clips": rows, "metadata": metadata(args, base_meta)}
    save_json(args.tag, out)
    return out


def mode_example(args, pipe, audio_obj, device, base_meta):
    """The README example (example/image.jpg 960x960 -> 624x624 by the released resize, example/wav.mp3, its own
    prompt), with the released constants (1,560 tokens per frame; 624x624 has 39*39 = 1,521)."""
    import shlex
    line = open("example/promot.txt").read().strip()
    img_rel, wav_rel, prompt = shlex.split(line)
    from PIL import Image
    img = resize_area16(Image.open(img_rel).convert("RGB"))
    img_path = "/tmp/af_inputs/example_624.png"
    os.makedirs("/tmp/af_inputs", exist_ok=True)
    img.save(img_path)
    import soundfile as sf
    import torchaudio  # noqa: F401
    wav_path = "/tmp/af_inputs/example.wav"
    a, sr = sf.read(wav_rel, dtype="float32")
    sf.write(wav_path, a, sr)
    out = {"tag": args.tag, "image_size_after_released_resize": list(img.size), "runs": {}}
    for mode in args.example_tokens.split(","):
        set_tokens_per_frame(pipe, 1560 if mode == "released" else (img.size[0] // 16) * (img.size[1] // 16))
        frames, ins, info = generate(pipe, audio_obj, img_path, wav_path, args.latents, args.seed, device,
                                     prompt=prompt)
        thwc = frames.permute(0, 2, 3, 1).numpy()
        path = f"{WORK}/{args.tag}_{mode}/example.mp4"
        write_mp4(path, thwc, wav_path)
        dec = read_mp4(path)
        strip_png(f"{KAO}/figures/avatarforcing_{args.tag}_{mode}_strip.png", dec,
                  np.linspace(1, dec.shape[0] - 1, 8).astype(int))
        out["runs"][mode] = {"tokens_constant": pipe.frame_seq_length, "frames": int(thwc.shape[0]), "path": path,
                             "sharpness_mp4_excl_frame0": sharpness_u8(dec[1:]),
                             "temporal_mp4": temporal_metrics(dec, af_boundaries(dec.shape[0])),
                             "summary": summarize_run(ins, thwc.shape[0])}
        print(f"[example {mode}] {thwc.shape} sharp {out['runs'][mode]['sharpness_mp4_excl_frame0']:.1f}", flush=True)
    out["metadata"] = metadata(args, base_meta)
    save_json(args.tag, out)
    return out


def mode_aura_metrics(args):
    """The same mp4-based metrics on AURA's quality-set clips already on the kao-work Volume (/work/qset/<cfg>)."""
    out = {"tag": args.tag, "configs": {}}
    for cfg in args.aura_configs.split(","):
        rows = []
        for img_rel, aud_rel, seed in clip_list(args):
            stem = f"{os.path.basename(img_rel).rsplit('.', 1)[0]}_{os.path.basename(aud_rel).rsplit('.', 1)[0]}_s{seed}"
            path = f"/work/qset/{cfg}/{stem}.mp4"
            if not os.path.exists(path):
                continue
            dec = read_mp4(path)
            rows.append({"clip": stem, "path": path, "frames": int(dec.shape[0]),
                         "resolution": [int(dec.shape[2]), int(dec.shape[1])], "sharpness_mp4": sharpness_u8(dec),
                         "temporal_mp4": temporal_metrics(dec, aura_boundaries(dec.shape[0]))})
            if stem == args.strip_clip:
                n = dec.shape[0]
                strip_png(f"{KAO}/figures/avatarforcing_aura_{cfg}_strip.png", dec, np.linspace(1, n - 1, 8).astype(int))
                hh, ww = dec.shape[1:3]
                box = (ww // 2 - hh // 4, hh // 2 - hh // 8, ww // 2 + hh // 4, hh // 2 + 3 * hh // 8)
                crop_strip_png(f"{KAO}/figures/avatarforcing_aura_{cfg}_seam.png", dec, list(range(9, 17)), box)
        out["configs"][cfg] = rows
        print(cfg, len(rows), "clips", flush=True)
    out["metadata"] = {"machine": os.environ.get("KAO_MACHINE"), "kao_git": os.environ.get("KAO_GIT"),
                       "command": " ".join(["python"] + sys.argv),
                       "date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                       "note": "AURA clips: bench/quality_set.py (results/qset_v1.json), 576x576, 16 fps"}
    save_json(args.tag, out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["speed", "quality", "example", "aura_metrics"])
    p.add_argument("--tag", required=True)
    p.add_argument("--res", choices=["576", "832x480"], default="576")
    p.add_argument("--tokens", choices=["fixed", "released"], default="fixed")
    p.add_argument("--image", default="media/ref_sample_3.png")
    p.add_argument("--audio", default="media/clip1.wav")
    p.add_argument("--images", default="media/ref_sample_1.png,media/ref_sample_2.png,media/ref_sample_3.png")
    p.add_argument("--audios", default="media/clip1.wav,media/clip4.wav")
    p.add_argument("--seeds", default="42,1042")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latents", type=int, default=37, help="latent frames incl. the reference; (n-1) % 4 == 0")
    p.add_argument("--audio-mode", choices=["offline", "streaming"], default="offline")
    p.add_argument("--ctx-frames", type=int, default=160, help="streaming wav2vec2 left context, 25 fps frames")
    p.add_argument("--strip-clip", default="ref_sample_3_clip1_s42")
    p.add_argument("--example-tokens", default="released,fixed")
    p.add_argument("--aura-configs", default="ref,steps2")
    args = p.parse_args()
    assert (args.latents - 1) % B_LAT == 0

    if args.mode == "aura_metrics":
        return mode_aura_metrics(args)
    paths = link_weights()
    import_upstream()
    device = torch.device("cuda")
    pipe, config, load_info = load_pipeline(device)
    after_load = torch.cuda.memory_allocated() / 2**30
    audio_obj = Audio(device)
    base_meta = {"weights_paths": paths, "load": load_info, "gpu_memory_after_load_gib": after_load,
                 "seed": args.seed if args.mode != "quality" else args.seeds,
                 "window_L": len(pipe.denoise_steps), "block_B_latent_frames": B_LAT, "passes_N": 1,
                 "context_noise": float(config.context_noise), "independent_first_frame": bool(config.independent_first_frame)}
    print("loaded", load_info, f"{after_load:.1f} GiB", flush=True)
    return {"speed": mode_speed, "quality": mode_quality, "example": mode_example}[args.mode](
        args, pipe, audio_obj, device, base_meta)


if __name__ == "__main__":
    # self-checks of the pure helpers
    assert audio_slice(0, 1) == (0, 1) and audio_slice(1, 5) == (1, 17) and audio_slice(13, 17) == (49, 65)
    assert af_boundaries(145)[:2] == [17, 33] and aura_boundaries(93)[:2] == [13, 29]
    flat = np.full((4, 32, 32, 3), 128, np.uint8)
    assert sharpness_u8(flat) == 0.0 and temporal_metrics(flat, [2])["mean_adjacent_diff"] == 0.0
    jump = np.zeros((5, 32, 32, 3), np.uint8)
    jump[2:] = 10
    jump[3] = 11
    jump[4] = 12
    tm = temporal_metrics(jump, [2])
    assert tm["boundary_diff_mean"] == 10.0 and tm["seam_ratio"] > 5, tm
    out = main()
    if out and "runs" in out and out.get("tokens_per_latent_frame"):  # speed
        for r in out["runs"].values():
            s = r["summary"]
            assert s["emitted_blocks"] == (out["config"]["latents"] - 1) // B_LAT
            assert s["video_frames"] == 1 + 16 * s["emitted_blocks"]
            assert s["step_wall_ms_full_windows"]["n"] >= 5
    if out and "clips" in out:  # quality
        assert all(c["frames"] == 1 + 16 * ((out["config"]["latents"] - 1) // B_LAT) for c in out["clips"])
        fc = out["clips"][0]["full_decode_check"]
        assert fc and fc["frames_streamed"] == fc["frames_full"] and fc["max_abs_u8"] <= 2.0, fc
    print("self-check passed")
