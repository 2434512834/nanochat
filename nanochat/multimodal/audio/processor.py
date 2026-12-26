"""PCM decoding and short-time spectral features without a torchaudio dependency."""

import wave

import numpy as np
import torch
from torch.nn import functional as F


def read_wave(source):
    """Read at most 60 seconds of signed 16-bit PCM, downmix then resample to 16 kHz."""
    with wave.open(source, "rb") as stream:
        n, rate, channels = stream.getnframes(), stream.getframerate(), stream.getnchannels()
        if (
            stream.getsampwidth() != 2
            or channels not in (1, 2)
            or not 8000 <= rate <= 96000
            or not 1 <= n <= rate * 60
        ):
            raise ValueError("Expected nonempty mono/stereo PCM16 at 8–96 kHz, at most 60 s")
        raw = stream.readframes(n)
    if len(raw) != n * channels * 2:
        raise ValueError("Truncated waveform")
    x = torch.tensor(np.frombuffer(raw, dtype="<i2"), dtype=torch.float32).view(n, channels)
    x = x.mean(1) / 32768
    if rate != 16000:
        length = max(1, round(n * 16000 / rate))
        x = F.interpolate(
            x.view(1, 1, 1, -1), size=(1, length), mode="bilinear", align_corners=False, antialias=True
        ).flatten()
    return x


def spectrum(x):
    if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Expected a nonempty finite waveform")
    window = torch.hann_window(400, dtype=x.dtype, device=x.device)
    frames = torch.stft(x, 400, hop_length=160, window=window, pad_mode="constant", return_complex=True)
    return F.adaptive_avg_pool1d(frames.abs().T.contiguous().log1p(), 64)


def process_audio(source):
    return spectrum(read_wave(source))
