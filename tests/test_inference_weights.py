"""Exercise separate train and generation loads from the same on-disk weights."""
from dataclasses import asdict

import pytest
import torch

from nanochat import checkpoint_manager as checkpoints
from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.inference import load_inference_model
from test_checkpoint_manager import make_tokenizer


@pytest.mark.parametrize("device_name,dtype", [
    ("cpu", "float32"), ("cuda", "float32"), ("cuda", "bfloat16"), ("cuda", "float16"),
])
def test_inference_weights_are_private_to_generation(tmp_path, monkeypatch, device_name, dtype):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if dtype == "bfloat16" and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("BF16 unavailable")
    device = torch.device(device_name)
    monkeypatch.setenv("NANOCHAT_DTYPE", dtype)
    monkeypatch.setattr(checkpoints, "get_base_dir", lambda: str(tmp_path))
    tokenizer = make_tokenizer()
    config = GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(), n_layer=2, n_head=1, n_kv_head=1,
                       n_embd=32, window_pattern="L", compute_dtype=dtype)
    original = GPT(config)
    original.init_weights()
    directory = tmp_path / checkpoints.CHECKPOINT_FAMILIES["base"] / "tiny"
    directory.mkdir(parents=True)
    checkpoints.save_checkpoint(directory, 1, original.state_dict(), None,
                                {"model_config": asdict(config), "context_policy": {"runtime_max_len": 6}},
                                tokenizer=tokenizer)
    path = directory / "model_000001.pt"
    saved = path.read_bytes()
    options = dict(model_tag="tiny", step=1, attention_backend="sdpa")
    training, _, _ = checkpoints.load_model("base", device, phase="train", **options)
    training.eval()
    baseline, _, _ = load_inference_model("base", device, resident_weights=False, **options)
    model, _, meta = load_inference_model("base", device, inference_context_len=4, **options)
    assert training.context_policy.runtime_max_len == 8
    assert baseline.context_policy.runtime_max_len == 6
    assert model.context_policy.runtime_max_len == 4
    if device_name == "cpu":
        with pytest.raises(ValueError, match="checkpoint runtime limit"):
            load_inference_model("base", device, inference_context_len=7, **options)
    report = meta["inference_weights"]
    active = dtype != "float32"
    assert report["enabled"] == active
    assert bool(report["converted_layers"]) == active
    assert (report["parameter_bytes_after"] < report["parameter_bytes_before"]) == active
    assert all(layer.weight.dtype == model.compute_dtype for layer in model.modules()
               if isinstance(layer, Linear))
    for other in (training, baseline):
        assert all(layer.weight.dtype == torch.float32 for layer in other.modules()
                   if isinstance(layer, Linear))
        torch.testing.assert_close(model.transformer.wte.weight, other.transformer.wte.weight)
        torch.testing.assert_close(model.resid_lambdas, other.resid_lambdas)
    ids = torch.tensor([[1, 2, 3, 4]], device=device)
    with torch.inference_mode():
        logits = model(ids)
        assert logits.dtype == torch.float32
        torch.testing.assert_close(logits, baseline(ids), rtol=0, atol=0)
    training.train()
    training(ids, ids).backward()
    assert torch.isfinite(training.lm_head.weight.grad).all()
    assert path.read_bytes() == saved


def test_inference_loader_rejects_training_model(monkeypatch):
    monkeypatch.setattr(checkpoints, "load_model", lambda *a, **kw: (torch.nn.Linear(2, 2), None, {}))
    with pytest.raises(RuntimeError, match="eval"):
        load_inference_model("base", "cpu")
