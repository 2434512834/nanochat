import json

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.gpt import GPT, GPTConfig
from nanochat.lora import attach, load_adapter, merge
from scripts.convert_model import load_native
from scripts.merge_lora import export_merged
from scripts.train_lora import train
from test_checkpoint_selection import publish_base


def test_rectangular_adapter_merge_and_qkv_pack():
    config = GPTConfig(sequence_len=8, vocab_size=256, n_layer=1, n_head=2,
                       n_kv_head=1, n_embd=64, window_pattern="L", compute_dtype="float32")
    model = GPT(config).eval()
    model.configure_attention_backend(torch.device("cpu"))
    tokens = torch.tensor([[1, 2, 3]])
    original_keys = set(model.state_dict())
    with torch.no_grad():
        original = model(tokens)
    adapters = attach(model, rank=4, alpha=8, targets=("attn.c_v",))
    value = adapters["transformer.h.0.attn.c_v"]
    assert value.weight.shape == (32, 64)
    assert value.a.shape == (4, 64) and value.b.shape == (32, 4)
    assert {name for name, p in model.named_parameters() if p.requires_grad} == {
        "transformer.h.0.attn.c_v.a", "transformer.h.0.attn.c_v.b",
    }
    attention = model.transformer.h[0].attn
    with pytest.raises(ValueError, match="merge adapters first"):
        attention.prepack_inference_qkv(torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(model(tokens), original, rtol=0, atol=0)
        value.b.normal_(std=0.1)
        dynamic = model(tokens)
        assert not torch.equal(dynamic, original)
        merge(model)
        assert set(model.state_dict()) == original_keys
        torch.testing.assert_close(model(tokens), dynamic, atol=1e-4, rtol=1e-4)
        attention.prepack_inference_qkv(torch.float32)
        torch.testing.assert_close(model(tokens), dynamic, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="Load an unpacked model"):
        attach(model, rank=4, alpha=8)


def test_train_and_publish_merged_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_manager, "get_base_dir", lambda: str(tmp_path))
    root = tmp_path / "base_checkpoints"
    source = publish_base(root / "tiny", runtime_limit=6)
    publish_base(root / "other")
    data = tmp_path / "chat.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "Q"},
                                             {"role": "assistant", "content": "A"}]}) + "\n", encoding="utf-8")
    adapter = tmp_path / "adapter.pt"
    trained = train("base", "tiny", data, adapter, rank=2)
    assert trained["updates"] == 1
    assert load_adapter(adapter)["base"]["checkpoint_id"] == source["checkpoint_id"]
    assert any(torch.count_nonzero(pair["b"]) for pair in load_adapter(adapter)["state"].values())
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match="base checkpoint"):
        export_merged("base", "other", adapter, merged)
    assert not merged.exists()
    receipt = export_merged("base", "tiny", adapter, merged)
    assert receipt["merge_logits_max_abs_error"] < 1e-4
    model, _ = load_native(merged)
    assert model.context_policy.runtime_max_len == 6
    assert not any(".base." in name for name in model.state_dict())
