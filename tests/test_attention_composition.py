import json

import pytest

from nanochat.attention.composition import load_attention_composition
from nanochat.attention import attention_class
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


@pytest.mark.parametrize("filename, expected", [
    ("gdn_qsa.json", "gdn+qsa"),
    ("kda_gated_dsa.json", "kda+dsa"),
])
def test_attention_composition_examples(filename, expected):
    name, options = load_attention_composition("configs/attention/" + filename)
    assert name == expected
    assert options


def test_attention_composition_rejects_unknown_options(tmp_path):
    path = tmp_path / "attention.json"
    path.write_text(json.dumps({"recurrent": "gdn", "readout": "qsa",
                                "options": {"unknown": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown attention"):
        load_attention_composition(path)


def test_attention_composition_requires_explicit_schedule(tmp_path):
    path = tmp_path / "attention.json"
    path.write_text(json.dumps({"recurrent": "gdn", "readout": "qsa",
                                "options": {"qsa_budget": 4}}), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit layout and schedule"):
        load_attention_composition(path)


def test_grouped_qsa_without_named_text_profile():
    config = GPTConfig(n_embd=32, n_head=4, n_kv_head=4, n_layer=4,
                       qsa_budget=4, attention_layout="grouped-qsa")
    assert config.attention_head_dim == 16
    model = GPT(config)
    assert model.transformer.h[0].attn.grouped_values
    assert model.transformer.h[3].attn.reference_selection
    assert parse_model_config(bind_model_config(config), require_digest=True) == config


def test_kda_last_readout_without_named_text_profile():
    config = GPTConfig(n_embd=32, n_head=4, n_kv_head=4, n_layer=5,
                       attention_variant="kda+dsa", sparse_budget=4,
                       attention_last_readout="readout", attention_readout_stride=3)
    assert [attention_class(config, i).__name__ for i in range(5)] == [
        "KimiDeltaAttention", "KimiDeltaAttention", "GatedDSA", "KimiDeltaAttention", "GatedDSA"]
    assert parse_model_config(bind_model_config(config), require_digest=True) == config


def test_kda_can_keep_periodic_final_layer_recurrent():
    config = GPTConfig(n_embd=32, n_head=4, n_kv_head=4, n_layer=4,
                       attention_variant="kda+dsa", sparse_budget=4,
                       attention_last_readout="recurrent")
    assert attention_class(config, 3).__name__ == "KimiDeltaAttention"


def test_attention_auto_and_implicit_checkpoint_are_rejected():
    from nanochat.model_config import validate_model_config

    with pytest.raises(ValueError, match="Invalid attention_layout"):
        validate_model_config(GPTConfig(attention_layout="auto"))
    with pytest.raises(ValueError, match="Invalid attention_last_readout"):
        validate_model_config(GPTConfig(attention_last_readout="auto"))
    document = bind_model_config(GPTConfig())
    del document["model_config"]["attention_layout"]
    with pytest.raises(ValueError, match="explicit attention"):
        parse_model_config(document)
