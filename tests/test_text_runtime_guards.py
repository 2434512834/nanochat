"""Regression coverage for public text inputs and profile-selected training options."""
import pytest
import torch

from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import detect, runtime, loss
from scripts.model_scale import build_model_meta, preview_model
from scripts.training_cli import base_parser, sft_parser
from test_checkpoint_manager import make_tokenizer, small_config


def test_padded_vocabulary_not_a_public_token():
    tok = make_tokenizer()
    model = GPT(small_config(tok)).eval()
    model.init_weights()
    engine = Engine(model, tok)
    queue = ContinuousBatch(engine, 2)
    assert model.transformer.wte.num_embeddings > model.config.vocab_size
    for ids in ([model.config.vocab_size], [0, -1], [True], [], [3.5]):
        with pytest.raises(ValueError):
            list(model.generate(ids, 1))
        with pytest.raises(ValueError):
            list(engine.generate_steps(ids, max_tokens=1))
        with pytest.raises(ValueError):
            queue.submit(ids, 1)
    assert not queue.pending and not queue.active


def test_sft_lr_cannot_be_silently_abbreviated():
    with pytest.raises(SystemExit):
        sft_parser().parse_args(["--matrix-l=0.123"])
    assert sft_parser().parse_args(["--matrix-lr=0.123"]).matrix_lr == .123


@pytest.mark.parametrize("flags", [
    ["--moe", "--experts=4", "--first-dense-layers=12"],
    ["--residual-span=13", "--gated-residual"],
])
def test_deep_config_does_not_invalidate_scaling_reference(flags):
    args = base_parser().parse_args(["--depth=20", *flags])
    target = preview_model(args, 32768, "float32")
    args.ffn_align, args.ffn_expansion = 128, 4
    args.ffn_activation, args.embedding_precision = "relu2", "C"
    ref = build_model_meta(args, 12, "mha", 32768, "float32", aspect_ratio=64)
    assert ref.config.n_layer == 12
    assert target.config.first_dense_layers == args.first_dense_layers
    assert target.config.residual_span == args.residual_span


@pytest.mark.parametrize("profile,ddp,fp8,steps", [
    ("a100", True, False, 32), ("a800", False, False, 3), ("h100", True, True, 32),
])
def test_auto_options_respect_graph_and_int32_limits(monkeypatch, profile, ddp, fp8, steps):
    # Simulate only policy resolution. No CUDA kernel or process group is involved.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: profile)
    monkeypatch.setattr(loss, "find_spec", lambda _: True)
    with torch.device("meta"):
        model = GPT(GPTConfig(n_layer=1, n_embd=64, n_head=1, n_kv_head=1,
                              vocab_size=32768, sequence_len=2048))
    model.configure_attention_backend("cpu", "sdpa")
    args = base_parser().parse_args(["--device-batch-size=32"])
    args.fp8 = fp8

    def resolve():
        return runtime.configure(model, args, torch.device("cuda"), ddp, detect.lookup(profile),
                                 remaining_microsteps=steps)
    report = resolve()
    assert not any(report[k] for k in ("graph", "compile_projection", "compile_rmsnorm", "fused_ce"))
    assert all(report["switches"][k] == "off" for k in
               ("cuda_graph", "compile_projection", "compile_rmsnorm", "fused_ce"))
    assert not model.require_fused_ce and not model.fused_softcap_ce
    args.fused_ce = "on"
    with pytest.raises(ValueError, match="fused-ce"):
        resolve()
    args.device_batch_size = 31
    assert resolve()["fused_ce"]
    args.cuda_graph = "on"
    with pytest.raises(ValueError, match="graph"):
        resolve()
