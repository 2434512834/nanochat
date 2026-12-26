"""No experiment data or trained model is required by this temporary fixture."""
from dataclasses import asdict, dataclass
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.serial_text import ask, train
from scripts.validation.reports import read, save


@dataclass
class Config:
    width: int = 1


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    path = tmp_path / "D01.001" / "runs" / "sample"
    path.mkdir(parents=True)
    source = train.source_hashes()
    source["experiments/serial_text/train.py"] = "older trainer"
    plan = dict(task="D01.001", mode="original", seed=37, segments=True, transitions=True,
                diagnostic=False, tokenizer="test", batch=2, source=source, limit=ask.LIMIT,
                model=asdict(Config()), backend="sdpa")
    save(path / "plan.json", plan)
    best = dict(step=1, score=[1, 2])
    checkpoint = path / "step-00001.pt"
    train.save_point(checkpoint, dict(step=1, trace=[{}], cursor=2, phase="dev", plan=plan,
                                     curve=[best], model={"weight": torch.tensor([[0.5]])}))
    save(path / "done.json", dict(best=best, checkpoint=checkpoint.name, sha256=train.sha256(checkpoint)))

    def mock_codec(mode, root):
        assert mode == "original" and root == tmp_path
        return SimpleNamespace(identity="test")

    def mock_network(seed, codec, **options):
        assert seed == 37 and codec.identity == "test"
        assert options["segments"] and options["transitions"]
        print("building dummy model")
        model = torch.nn.Linear(1, 1, bias=False)
        model.config = Config()
        model.attention_backend = "sdpa"
        return model

    monkeypatch.setattr(ask, "Codec", mock_codec)
    monkeypatch.setattr(ask, "network", mock_network)
    return path


def test_cli_isolated_json(tmp_path, candidate, monkeypatch, capsys):
    prompts = ["  问题甲  ", "问题乙\n"]
    seen = []
    raw = dict(tokens=[1, 2], stop="invalid_utf8", output="\ufffd", raw_hex="ff")

    def mock_generator(model, codec, questions):
        assert not model.training and not model.weight.requires_grad
        assert model.weight.item() == .5 and len(questions) == 1
        seen.extend(questions)
        return [raw]

    monkeypatch.setattr(ask, "generate", mock_generator)
    ask.main(["sample", *prompts, "--root", str(tmp_path)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert seen == prompts
    info = dict(kind="development", step=1, sha256=read(candidate / "done.json")["sha256"], run="sample")
    assert rows == [dict(**info, input=q, **raw) for q in prompts]


@pytest.mark.parametrize(("key", "value", "error"), [
    ("task", "D01.002", "development"), ("diagnostic", True, "development"),
    ("segments", False, "position"), ("tokenizer", "different", "tokenizer"),
    ("source", {}, "matching source"), ("limit", 1, "decoding budget"),
])
def test_plan_rejections(tmp_path, candidate, key, value, error):
    path = candidate / "plan.json"
    save(path, {**read(path), key: value})
    with pytest.raises(ValueError, match=error):
        ask.load_candidate(tmp_path, "sample")


def test_missing_char_snapshot_is_never_created(tmp_path, candidate):
    path = candidate / "plan.json"
    save(path, {**read(path), "mode": "char"})
    with pytest.raises(FileNotFoundError, match="character tokenizer"):
        ask.load_candidate(tmp_path, "sample")
    assert not (tmp_path / "characters").exists()


def test_checkpoint_tampering(tmp_path, candidate):
    path = candidate / "done.json"
    done = read(path)
    save(path, {**done, "checkpoint": "../other.pt"})
    with pytest.raises(ValueError, match="candidate"):
        ask.load_candidate(tmp_path, "sample")
    save(path, done)
    (candidate / done["checkpoint"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest mismatch"):
        ask.load_candidate(tmp_path, "sample")


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="run name"):
        ask.load_candidate(tmp_path, "../sample")
    with pytest.raises(SystemExit):
        ask.main(["sample", "  ", "--root", str(tmp_path)])
