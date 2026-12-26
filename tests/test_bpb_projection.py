"""Standalone BPB reuses the native chunked loss without changing other modes."""

import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from eval.loss_eval import evaluate_bpb
from nanochat.gpt import GPT, GPTConfig
from eval import base_eval


def _model():
    config = GPTConfig(sequence_len=8, vocab_size=67, n_layer=1, n_head=1, n_kv_head=1,
                       n_embd=32, window_pattern="L", compute_dtype="float32")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        model = GPT(config).eval()
        model.init_weights()
        model.configure_attention_backend(torch.device("cpu"), "sdpa")
    return model


@pytest.mark.parametrize("breakdown", [False, True])
def test_cli_chunks_native_bpb_with_masked_positions_and_restores_before_core(
    breakdown, tmp_path, monkeypatch, capsys,
):
    model = _model()
    source = tmp_path / "val" / "data.parquet"
    source.parent.mkdir()
    pq.write_table(pa.table({"text": ["first", "second"], "language": ["en", "zh"]}), source)
    refs = [
        {"ref": [1, 0, 0, i], "file": str(source), "row": 0, "start": start, "placed_tokens": count}
        for i, (start, count) in enumerate(((0, 3), (3, 6)))
    ]
    state = {"batch_metrics": {"documents_started": 2}, "packed_refs": refs}
    x = torch.tensor([[0, 66, 2, 0, 1, 3, 5, 6]])
    y = torch.tensor([[66, 2, -1, 1, 3, 5, 6, -1]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.int32)
    batches = [(x, y, state, docs)]
    token_bytes = torch.ones(67, dtype=torch.int64)
    token_bytes[[0, 3]] = 0
    token_bytes[66] = 4
    dense = evaluate_bpb(model, batches, 1, token_bytes, reset_document_positions=True)
    projected = []
    project = model._project_logits

    def record_projection(states):
        projected.append(states.numel() // states.size(-1))
        return project(states)

    def core(current, *args, **kwargs):
        assert current is model and current.loss_chunk_size == 0
        assert "loss_chunk_size" not in vars(current)
        return {"results": {}, "centered_results": {}, "core_metric": 0.0}

    monkeypatch.setattr(model, "_project_logits", record_projection)
    monkeypatch.setattr(base_eval, "compute_init", lambda *_: (False, 0, 0, 1, torch.device("cpu")))
    monkeypatch.setattr(base_eval, "compute_cleanup", lambda: None)
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: None)
    monkeypatch.setattr(base_eval, "evaluate_core", core)
    monkeypatch.setattr(base_eval, "get_base_dir", lambda: str(tmp_path))
    monkeypatch.setattr(base_eval, "get_token_bytes", lambda **kwargs: token_bytes)
    monkeypatch.setattr(base_eval, "load_model", lambda *a, **kw: (
        model, object(), {"step": 1, "model_config": {"sequence_len": 8}},
    ))
    loader = ("tokenizing_distributed_data_loader_with_state_bos_bestfit" if breakdown
              else "tokenizing_distributed_data_loader_bos_bestfit")
    monkeypatch.setattr(base_eval, loader, lambda *a, **kw: batches)
    argv = ["base_eval", "--eval=bpb,core", "--split=val", f"--dataset-path={tmp_path}",
            "--device-type=cpu", "--device-batch-size=1", "--split-tokens=8",
            "--independent-documents", "--reset-document-positions", "--bpb-loss-chunk-size=3"]
    monkeypatch.setattr(sys, "argv", argv + (["--bpb-breakdown"] if breakdown else []))
    base_eval.main()
    assert projected == [3, 3, 2]
    output = capsys.readouterr().out
    assert float(output.split("val bpb: ")[1].split()[0]) == pytest.approx(dense, abs=2e-6)
    if breakdown:
        artifact, = (tmp_path / "base_eval").glob("*_val_bpb_*.json")
        report = json.loads(artifact.read_text(encoding="utf-8"))
        assert report["evaluation"]["bpb_loss_chunk_size"] == 3
        assert report["overall"]["bpb"] == pytest.approx(dense)
        assert report["overall"]["target_count"] == 5
        assert report["dimensions"]["language"]["en"]["scored_bytes"] == 5
        assert report["dimensions"]["language"]["zh"]["scored_bytes"] == 3


def test_bpb_chunk_size_restores_per_model_settings_on_failure():
    first, second = _model(), _model()
    first.loss_chunk_size = 7
    with pytest.raises(ValueError, match="zero valid target bytes"):
        with base_eval._bpb_loss_chunks(first, 2), base_eval._bpb_loss_chunks(second, 3):
            assert (first.loss_chunk_size, second.loss_chunk_size) == (2, 3)
            evaluate_bpb(first, [], 1, torch.ones(67, dtype=torch.int64))
    assert (first.loss_chunk_size, second.loss_chunk_size) == (7, 0)
    assert "loss_chunk_size" not in vars(second)
    with base_eval._bpb_loss_chunks(first, 0):
        assert first.loss_chunk_size == 7


@pytest.mark.parametrize("mode,size,reason", [
    ("core", 1, "requires BPB"),
    ("bpb", -1, "must be nonnegative"),
    ("bpb", 1, "requires a native nanochat GPT"),
])
def test_bpb_chunk_size_rejects_incompatible_requests(mode, size, reason, monkeypatch, capsys):
    monkeypatch.setattr(base_eval, "compute_init", lambda *_: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(base_eval, "load_model", lambda *a, **kw: (object(), object(), {}))
    monkeypatch.setattr(sys, "argv", [
        "base_eval", f"--eval={mode}", f"--bpb-loss-chunk-size={size}", "--device-type=cpu",
    ])
    with pytest.raises(SystemExit):
        base_eval.main()
    assert reason in capsys.readouterr().err
