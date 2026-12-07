# Test inputs

- `clip1.wav`, `clip4.wav`: copied from moshi-rt `audio/` (30 s mono, 24 kHz). Built from LibriSpeech test-clean
  (Panayotov et al., 2015), CC BY 4.0; underlying LibriVox recordings are public domain. clip1 = speaker 121 (F),
  utterances 121-121726-0000..0004; clip4 = speaker 1089 (M), 1089-134686-0000..0005. Joined with 0.35 s gaps, cut to
  30 s, resampled 16 to 24 kHz, peak-normalised to 0.7 (moshi-rt scripts/make_clips.py).
- `ref_sample_*.png`: first frame of Kyutai's AURA-1.3B sample videos (huggingface.co/kyutai/AURA-1.3B, assets/),
  CC BY-NC 4.0. Used as reference portraits for timing only; not redistributed in the public repo.
