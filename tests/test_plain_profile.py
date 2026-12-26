"""Compatibility and numerical checks for the independent plain baseline."""
from dataclasses import replace
import json

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from scripts import launch_text
from test_checkpoint_manager import make_tokenizer
from test_quality_routes import DEVICES


@pytest.fixture(autouse=True)
def _strict_fp32():
    # CUDA checkpoint loads can enable TF32. Keep the FP32 cache oracle
    # independent of test order and restore the caller's policy afterwards.
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def config():
    return GPTConfig(sequence_len=32, n_layer=3, n_head=4, n_kv_head=2, n_embd=64,
                     vocab_size=make_tokenizer().get_vocab_size(), compute_dtype="float32",
                     text_profile="plain", ffn_activation="swiglu")


@pytest.mark.parametrize("device", DEVICES)
def test_plain_forward_backward_and_chunked_cache(device):
    torch.manual_seed(570)
    cfg = config()
    plain, native = GPT(cfg).to(device), GPT(replace(cfg, text_profile="native")).to(device)
    for net in (plain, native):
        net.init_weights()
        net.fused_softcap_ce = False
        net.configure_attention_backend(device, "sdpa")
    with torch.no_grad():
        for block in plain.transformer.h:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        for name, p in plain.named_parameters():
            native.get_parameter(name).copy_(p)
        native.resid_lambdas.fill_(1)
        native.x0_lambdas.zero_()
        native.smear_lambda.zero_()
        native.backout_lambda.zero_()
    assert plain.num_scaling_params()["scalars"] == 0
    assert set(native.state_dict()) - set(plain.state_dict()) == {
        "resid_lambdas", "x0_lambdas", "backout_lambda", "smear_lambda", "smear_gate.weight"}
    opt = plain.setup_optimizer()
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in plain.parameters()}
    ids = torch.randint(1, 200, (1, 32), device=device)
    documents = torch.arange(32, device=device)[None, :] // 8
    for net in (native, plain):
        loss = net(ids, ids.roll(-1, 1), document_ids=documents, reset_document_positions=True)
        assert loss.isfinite()
        loss.backward()
    for name, param in plain.named_parameters():
        torch.testing.assert_close(param.grad, native.get_parameter(name).grad, rtol=1e-5, atol=1e-6)
    before = plain.lm_head.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, plain.lm_head.weight)
    plain.eval()
    with torch.inference_mode():
        full = plain(ids)
        cache = KVCache(1, 2, 32, 16, 3, device, torch.float32)
        chunks = [plain(x, kv_cache=cache) for x in ids.split([6, 25, 1], dim=1)]
        assert cache.prev_embedding is None
        torch.testing.assert_close(torch.cat(chunks, 1), full, atol=1e-6, rtol=1e-5)
        with pytest.raises(ValueError, match="capacity"):
            plain(ids[:, :1], kv_cache=cache)


def test_checkpoint_profiles_are_distinct(tmp_path):
    cfg = config()
    native = replace(cfg, text_profile="native")
    assert bind_model_config(native)["model_config_sha256"] != bind_model_config(cfg)["model_config_sha256"]
    for c in (cfg, native):
        net = GPT(c)
        net.init_weights()
        root = tmp_path/c.text_profile
        save_checkpoint(root, 0, net.state_dict(), None, bind_model_config(c), tokenizer=make_tokenizer())
        restored, _, _ = build_model(root, 0, torch.device("cpu"), "eval")
        assert restored.config.text_profile == c.text_profile
        torch.testing.assert_close(restored.state_dict(), net.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("extra", [
    dict(ngram_buckets=100), dict(attention_output_gate=True), dict(residual_mode="learned"),
    dict(residual_span=2), dict(dsa_top_k=4), dict(mtp_attention=True), dict(mx_qat=True),
    dict(ffn_activation="geglu"), dict(vision_image_size=16), dict(experts=4),
])
def test_plain_rejects_experiments(extra):
    with pytest.raises(ValueError):
        GPT(replace(config(), **extra))


def test_plain_plan_is_explicit(capsys):
    launch_text.main(["a100", "--plan", "--backbone=plain", "--no-teacher"])
    spec = json.loads(capsys.readouterr().out)
    args = spec["stages"][1]["args"]
    assert {"--text-profile=plain", "--attention=gqa-4", "--ffn-activation=swiglu",
            "--no-mtp", "--ngram-buckets=0", "--model-type=dense", "--fim-rate=0"} <= set(args)
    assert not any(s["mode"] == "indexer" for s in spec["stages"])
    assert all(s["objective"] != "fim" for s in spec["mid_training"]["stages"])
