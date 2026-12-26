import io
import zipfile
from pathlib import Path

import pytest
import torch
from multimodal_cases import config, manifest, pictures, roundtrip

from nanochat.multimodal.image import Encoder
from nanochat.multimodal.image.data import SPEC
from nanochat.multimodal.image.processor import process_image
from nanochat.multimodal.image.train import train
from nanochat.multimodal.records import load_dataset
from nanochat.multimodal.runner import restore


def test_image_entry(tmp_path, monkeypatch, capsys):
    roundtrip(tmp_path, "image", "classification", pictures(tmp_path), monkeypatch, capsys)


def test_resume_data_binding_and_integrity(tmp_path):
    data = manifest(tmp_path, pictures(tmp_path))
    cfg = config("image", "classification")
    stage, final, direct = (tmp_path / name for name in ("one.pt", "two.pt", "full.pt"))
    train(config=cfg, data=data, out=stage)
    train(config=cfg, data=data, out=final, resume=stage)
    train(config=cfg, data=data, out=direct, epochs=2)
    _, continued = restore(SPEC, final)
    _, reference = restore(SPEC, direct)
    for key in ("model", "optimizer"):
        torch.testing.assert_close(continued[key], reference[key], rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        train(config=cfg, data=data, out=stage)
    malformed = torch.load(stage, weights_only=True)
    malformed["optimizer"]["state"].pop(0)
    torch.save(malformed, tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="optimizer state"):
        train(config=cfg, data=data, out=tmp_path / "bad.pt", resume=tmp_path / "missing.pt")
    (tmp_path / "A.png").write_bytes((tmp_path / "B.png").read_bytes())
    with pytest.raises(ValueError, match="mismatch"):
        train(config=cfg, data=data, out=tmp_path / "bad.pt", resume=stage)
    assert not (tmp_path / "bad.pt").exists()
    broken = tmp_path / "broken.pt"
    broken.write_bytes(final.read_bytes()[:64])
    with pytest.raises(zipfile.BadZipFile):
        restore(SPEC, broken)


def test_image_normalization_and_bad_manifest(tmp_path):
    data = manifest(tmp_path, pictures(tmp_path))
    pixels = process_image(io.BytesIO((tmp_path / "A.png").read_bytes()))
    assert pixels.shape == (3, 32, 32)
    torch.testing.assert_close(pixels[:, 3, 4], torch.tensor([1.0, -1.0, -1.0]))
    with pytest.raises(ValueError):
        Encoder(size=33)
    with pytest.raises(ValueError):
        Encoder()(torch.zeros(1, 3, 32, 31))
    for raw in [
        "",
        "\n",
        '{"image":"A.png","image":"B.png"}',
        '{"x":NaN}',
        '{"label":"\\ud800"}',
        '{"image":"A.png","label":"", "extra":1}',
        '{"image":"A.png","label":"x","extra":1}',
    ]:
        data.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            load_dataset(SPEC, data, {"task": "classification"})
    with pytest.raises(ValueError):
        train(
            config=config("image", "classification"),
            data=manifest(tmp_path, pictures(tmp_path)[:1]),
            out=Path(tmp_path) / "single.pt",
        )
