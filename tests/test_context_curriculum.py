import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config

from nanochat.checkpoint_manager import build_model, save_checkpoint
from eval.context_curriculum import (
    LEVELS,
    POSITIONS,
    evaluate_checkpoint,
    judge,
    probe,
)
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.admission import SplitGuard
from nanochat.training_routes.context_extension import CorpusWindows, check_extension_data
from scripts.stage_train import main
from scripts.training_cycle import validate


def test_windows():
    tok = make_tokenizer()
    args = SimpleNamespace(
        fim_rate=0.0,
        task=[("code", "x")],
        replay=True,
        replay_validation=True,
        corpus_context=[["code", "12", "3"], ["replay", "6", "0"]],
    )
    windows = CorpusWindows(args, 16)
    row = {"order_id": "A", "text": "中文ABCD" * 11}
    chunks = list(windows.encode(row, "code", tok, None, False))
    assert all(len(x) <= 12 for ((x, _),) in chunks)
    assert all(labels[:3] == [-100] * 3 for ((_, labels),) in chunks[1:])
    assert [v for ((_, ys),) in chunks for v in ys if v != -100] == tok.encode(row["text"])
    assert max(len(e[0][0]) for e in windows.encode(row, "replay", tok, None, False)) == 6
    assert (
        max(len(e[0][0]) for e in windows.encode(dict(row, context_tokens=5), "code", tok, None, False)) == 5
    )
    for invalid in ({"context_tokens": 13}, {"overlap_tokens": 12}, {"context_tokens": True}):
        with pytest.raises(ValueError):
            list(windows.encode(dict(row, **invalid), "code", tok, None, False))
    guard = SplitGuard("cpt")
    guard.check(row, True)
    with pytest.raises(ValueError):
        guard.check(dict(row, text="another part"), False)


def test_extension_requires_full_length_in_primary_train():
    def sample(length):
        return ((list(range(length)), list(range(length))),)

    datasets = {"train": [sample(4)], "replay": [sample(8)]}
    with pytest.raises(ValueError, match="primary training"):
        check_extension_data(datasets, [sample(8)], 4, 8)
    datasets["train"].append(sample(8))
    check_extension_data(datasets, [sample(8)], 4, 8)
    with pytest.raises(ValueError, match="validation"):
        check_extension_data(datasets, [sample(4)], 4, 8)


def test_levels_and_probe_evidence():
    tok = make_tokenizer()
    spec = json.loads(Path("configs/training/context_curriculum.example.json").read_bytes())
    stages = validate(spec)
    assert [
        int(next(a.split("=")[1] for a in s["args"] if a.startswith("--extend-context-to")))
        for s in stages
        if s["mode"] == "context"
    ] == list(LEVELS)[1:-1]
    for length, kind in LEVELS.items():
        ids, expected, spans = probe(tok, length, 16, kind, "test")
        assert len(ids) == length - 16 and len(spans) == 3
        assert spans[0][0] < length * 0.15 and spans[-1][0] > length * 0.8
        assert abs(spans[1][0] - length * 0.5) < length * 0.15
        assert expected.lstrip("-").isdigit()


def test_independent_gates():
    config = {"min_retrieval": 0.7, "min_understanding": 0.6, "max_drop": 0.1}

    def report(score):
        return {
            "task": "code",
            "supported": True,
            "rows": [{"input_hash": "x"}],
            "scores": {"head": 0.9, "middle": 0.9, "tail": 0.9, "code": score},
        }

    assert judge({"2048": report(0.5)}, {}, config) == ["2048:code"]
    old = {"2048": report(0.95)}
    current = {"2048": report(0.75), "4096": report(0.9)}
    assert judge(current, old, config) == ["2048:code"]
    current["4096"]["scores"]["head"] = 0.5
    assert "4096:head" in judge(current, old, config)
    current["2048"]["rows"][0]["input_hash"] = "changed"
    with pytest.raises(ValueError):
        judge(current, old, config)


def test_real_cpt_and_context_probe(tmp_path, monkeypatch):
    tok = make_tokenizer()
    cfg = replace(small_config(tok), sequence_len=256, compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    src, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    args = [
        "cpt",
        "--device=cpu",
        "--steps=1",
        "--source-dir",
        str(src),
        "--source-step=0",
        "--output-dir",
        str(out),
        "--extend-context-to=512",
        "--example-storage=disk",
        "--corpus-context",
        "train",
        "512",
        "64",
        "--corpus-context",
        "replay",
        "128",
        "0",
        "--replay-fraction=0.25",
        "--accumulation-steps=8",
    ]
    for name, word in [("train", "d"), ("validation", "e"), ("replay", "c")]:
        path = tmp_path / name
        path.write_text(json.dumps({"text": word * 960, "order_id": name}))
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    main("cpt")
    _, _, meta = build_model(out, 1, torch.device("cpu"), "eval")
    stage = meta["stage_training"]
    assert stage["corpus_windows"]["train"]["512/64"]["targets"] == 960
    assert stage["exposure"]["fim_sequences"] == 0
    assert stage["exposure"]["corpus/replay/sequences"] > 0
    cfg = {"repeats": 1, "budget": 12, "min_retrieval": 1, "min_understanding": 1, "max_drop": 0}
    report = evaluate_checkpoint(out, 1, meta["checkpoint_id"], cfg, {})
    level = report["levels"]["512"]
    assert level["supported"] and len(level["rows"]) == len(POSITIONS) + 1
    assert all(row["input_tokens"] == 500 for row in level["rows"])
    assert report["failures"]

def test_8k_context_plan():
    spec = json.loads(Path("configs/training/context_8k.example.json").read_bytes())
    stages = validate(spec)
    assert "--context-overlap=256" in stages[1]["args"]
    assert [s["args"][0] for s in stages[2:]] == ["--extend-context-to=4096", "--extend-context-to=8192"]
