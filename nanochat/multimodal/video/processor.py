"""Bounded timestamp-aware decoding of short clips and external PCM alignment."""

import math
from itertools import pairwise

import numpy as np
import torch

from ..audio.processor import spectrum


def decode_video(source, size=32, max_frames=16):
    """Uniformly sample by frame index, preserving actual presentation times."""
    try:
        import av
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Install av and Pillow to decode video") from exc

    if (
        type(max_frames) is not int
        or not 2 <= max_frames <= 256
        or type(size) is not int
        or not 1 <= size <= 256
    ):
        raise ValueError("max_frames must be in [2,256] and size in [1,256]")
    frames, times = [], []
    with av.open(source, options={"protocol_whitelist": "pipe"}) as container:
        if not container.streams.video:
            raise ValueError("No video stream")
        for frame in container.decode(video=0):
            if len(frames) == 512 or frame.width * frame.height > 4096 * 2160:
                raise ValueError("Clip exceeds decode budget (512 frames or 4K)")
            t = frame.time
            if t is None or not math.isfinite(t) or (times and t <= times[-1]):
                raise ValueError("Missing or non-monotonic presentation timestamps")
            times.append(t)
            image = ImageOps.pad(frame.to_image(), (size, size), method=Image.Resampling.BICUBIC)
            frames.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1))
    if len(frames) < 2:
        raise ValueError("At least two frames are required")
    indices = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int)
    pixels = torch.stack([frames[i] for i in indices]).float().div_(127.5).sub_(1.0)
    return pixels, [times[i] - times[0] for i in indices]


def align_audio(waveform, times, offset_ms=0):
    """Sample the spectrogram at each video PTS, using linear interpolation."""
    if type(offset_ms) not in (int, float) or not -60000 <= offset_ms <= 60000:
        raise ValueError("Invalid audio offset")
    if not times or any(not math.isfinite(t) for t in times) or any(a >= b for a, b in pairwise(times)):
        raise ValueError("Expected strictly increasing timestamps")
    seconds = torch.tensor(times, dtype=torch.float64) + offset_ms / 1000
    if seconds.min() < 0 or seconds.max() >= waveform.numel() / 16000:
        raise ValueError("Audio does not cover every sampled frame")
    features = spectrum(waveform)
    bins = seconds * 100  # 160 audio samples per hop
    left = bins.long()
    right = (left + 1).clamp_max(len(features) - 1)
    return torch.lerp(features[left], features[right], (bins - left).float()[:, None])
