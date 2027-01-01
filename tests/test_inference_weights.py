"""Exercise separate train and generation loads from the same on-disk weights."""
from dataclasses import asdict

import pytest
import torch

from nanochat import checkpoint_manager as checkpoints
from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.inference import load_inference_model
from test_checkpoint_manager import make_tokenizer


def _count_weight_copies(model, inputs, monkeypatch):
    weights = {layer.weight.data_ptr() for layer in model.modules() if isinstance(layer, Linear)}
    copies = []
    original = torch.Tensor.to

    def observe(tensor, *args, **kwargs):
        result = original(tensor, *args, **kwargs)
        if tensor.data_ptr() in weights and result.data_ptr() != tensor.data_ptr():
            copies.append(tensor.data_ptr())
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", observe)
        model(inputs)
        model(inputs)
    return len(copies)


@pytest.mark.parametrize("device_name,dtype", [
    ("cpu", "float32"), ("cuda", "float32"), ("cuda", "bfloat16"),
])
def test_inference_weights_are_private_to_generation(tmp_path, monkeypatch, device_name, dtype):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if dtype == "bfloat16" and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("BF16 unavailable")
    device = torch.device(device_name)
    monkeypatch.setenv("NANOCHAT_DTYPE", dtype)
    monkeypatch.setenv("NANOCHAT_INFER_DTYPE", dtype)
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
    options["diagnostic_checkpoint"] = True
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
        if active:
            assert _count_weight_copies(baseline, ids, monkeypatch) >= 2
            assert _count_weight_copies(model, ids, monkeypatch) == 0
    training.train()
    training(ids, ids).backward()
    assert torch.isfinite(training.lm_head.weight.grad).all()
    assert path.read_bytes() == saved


def test_inference_loader_uses_its_own_defaults_and_rejects_training_model(monkeypatch):
    monkeypatch.delenv("NANOCHAT_INFER_DTYPE", raising=False)
    monkeypatch.delenv("NANOCHAT_INFER_ATTENTION_BACKEND", raising=False)
    monkeypatch.setenv("NANOCHAT_DTYPE", "invalid-legacy-dtype")
    monkeypatch.setenv("NANOCHAT_ATTENTION_BACKEND", "invalid-legacy-backend")

    def load_model(*args, attention_backend, precision_policy, **kwargs):
        assert attention_backend is None
        assert precision_policy.dtype == torch.float32
        return torch.nn.Linear(2, 2), None, {}

    monkeypatch.setattr(checkpoints, "load_model", load_model)
    with pytest.raises(RuntimeError, match="eval"):
        load_inference_model("base", "cpu")


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required")
def test_tied_fp32_head_is_reported_as_shared_without_conversion(monkeypatch):
    config = GPTConfig(sequence_len=8, vocab_size=128, n_layer=1, n_head=2, n_kv_head=1, n_embd=64,
                       text_profile="plain", tie_word_embeddings=True, embedding_precision="C",
                       compute_dtype="bfloat16", window_pattern="L")
    with torch.device("cuda"):
        model = GPT(config)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    weight = model.transformer.wte.weight
    monkeypatch.setattr(checkpoints, "load_model", lambda *args, **kwargs: (model.eval(), None, {}))
    loaded, _, meta = load_inference_model("base", "cuda", inference_dtype="bfloat16")
    report = meta["inference_weights"]
    assert loaded.lm_head.weight is weight
    assert report["lm_head_tied"] and report["lm_head_weight_dtype"] == "torch.float32"
    assert report["converted_layers"] and "lm_head" not in report["converted_layers"]
    assert report["attention_backend"] == "sdpa"
