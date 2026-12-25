"""Reproduce the D32 validation rejection on a single CPU indexer update."""
from dataclasses import replace
import json
import math
import sys

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import indexer_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("mass", [None, .213462, math.nextafter(.5, 0), .5])
def test_low_sparse_mass_must_not_publish_indexer(tmp_path, monkeypatch, mass):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    tok = make_tokenizer()
    config = replace(small_config(tok), dsa_top_k=2, compute_dtype="float32")
    src, dst = tmp_path / "base", tmp_path / "indexer"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(config)
        model.init_weights()
    save_checkpoint(src, 1, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(json.dumps({"text": "abcdefgh"}) + "\n")
    val.write_text(json.dumps({"text": "ijklmnop"}) + "\n")
    monkeypatch.setattr(sys, "argv", ["indexer", "--source-dir", str(src), "--source-step", "1",
                        "--output-dir", str(dst), "--device", "cpu", "--cuda-graph", "off",
                        "--data", str(train), "--lm-weight", ".2", "--expected-steps", "1",
                        "--validation", str(val), "--min-mass", ".5"])
    summary = indexer_train.IndexTeacher.summary
    calls = []

    def inject_validation(self):
        metrics = summary(self)
        if not self.train:
            # Change only the held-out statistic. The sparse forward, LM loss,
            # backward, optimizer and checkpoint publication are production code.
            assert metrics["sparse_queries"] > 0 and metrics["sparse_mass"] is not None
            calls.append(metrics["sparse_queries"])
            return dict(metrics, sparse_mass=mass)
        return metrics

    monkeypatch.setattr(indexer_train.IndexTeacher, "summary", inject_validation)
    with torch.random.fork_rng(devices=[]):
        if mass is None or mass < .5:
            with pytest.raises(ValueError, match="Indexer validation coverage below min-mass"):
                indexer_train.run()
            for pattern in ("meta_*.json", "model_*.pt", "optim_*.pt"):
                assert not list(dst.rglob(pattern))
        else:
            indexer_train.run()
            loaded, _, meta = build_model(dst, 1, torch.device("cpu"), "eval")
            assert meta["indexer_quality"]["sparse_mass"] == .5
            original = model.state_dict()
            assert any(not torch.equal(p, original[k]) for k, p in loaded.named_parameters()
                       if ".index_" in k)
    assert len(calls) == 1
