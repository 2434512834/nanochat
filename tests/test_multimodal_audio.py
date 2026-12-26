import io

import pytest
import torch
from multimodal_cases import roundtrip, waves

from nanochat.multimodal.audio import Encoder
from nanochat.multimodal.audio.processor import read_wave, spectrum


@pytest.mark.parametrize("task", ["asr", "sound"])
def test_audio_entry(tmp_path, task, monkeypatch, capsys):
    roundtrip(tmp_path, "audio", task, waves(tmp_path), monkeypatch, capsys)


def test_pcm_rate_spectrum_and_input_boundaries(tmp_path):
    waves(tmp_path)
    raw = (tmp_path / "220.wav").read_bytes()
    x = read_wave(io.BytesIO(raw))
    assert x.shape == (8000,)
    assert torch.fft.rfft(x).abs().argmax() == 110  # half-second clip, 2 Hz per bin
    features = spectrum(x)
    assert features.shape == (51, 64)
    assert not features.equal(spectrum(torch.zeros_like(x)))
    torch.testing.assert_close(spectrum(torch.zeros(1)), torch.zeros(1, 64))
    for bad in (torch.empty(0), torch.tensor([torch.inf])):
        with pytest.raises(ValueError):
            spectrum(bad)
    with pytest.raises(ValueError, match="Truncated"):
        read_wave(io.BytesIO(raw[:-4]))
    with pytest.raises(ValueError):
        Encoder()(torch.empty(2, 0, 64))
