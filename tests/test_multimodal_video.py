import io

import pytest
import torch
from multimodal_cases import movies, roundtrip, waves

from nanochat.multimodal.audio.processor import spectrum
from nanochat.multimodal.video import Encoder
from nanochat.multimodal.video.processor import align_audio, decode_video


@pytest.mark.parametrize("task", ["temporal", "alignment"])
def test_video_entry(tmp_path, task, monkeypatch, capsys):
    rows = movies(tmp_path)
    if task == "alignment":
        sound = waves(tmp_path)[0]["audio"]
        rows = [
            {"video": rows[0]["video"], "audio": sound, "offset_ms": offset, "label": label}
            for offset, label in [(0, "原始"), (75, "偏移")]
        ]
    roundtrip(tmp_path, "video", task, rows, monkeypatch, capsys)


def test_video_sampling_and_time_alignment(tmp_path):
    movies(tmp_path)
    clip = io.BytesIO((tmp_path / "0.mp4").read_bytes())
    frames, times = decode_video(clip, max_frames=2)
    assert times == pytest.approx([0, 0.3])
    assert frames[1].mean() > frames[0].mean()
    model = Encoder()
    assert not model(frames[None]).mean(1).equal(model(frames.flip(0)[None]).mean(1))
    x = torch.randn(8000)
    aligned = align_audio(x, times, offset_ms=5)
    features = spectrum(x)
    torch.testing.assert_close(aligned, (features[[0, 30]] + features[[1, 31]]) / 2)
    assert not model(frames[None], aligned[None]).equal(model(frames[None]))
    for invalid in ([0, 0.5], [0, -1], [0, 0], [0, float("nan")], []):
        with pytest.raises(ValueError):
            align_audio(x, invalid)
    with pytest.raises(ValueError):
        model(frames[None], torch.zeros(1, 1, 64))
