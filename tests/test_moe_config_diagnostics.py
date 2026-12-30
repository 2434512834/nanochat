"""MoE previews, checkpointed router diagnostics and global BASE accounting."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint
from nanochat.gpt import GPT, GPTConfig
from scripts import training_cli
from scripts.model_scale import build_model_meta, preview_model
from scripts.moe_diagnostics import diagnose
from test_base_signal_resume import _make_tokenizer, _write_shard


@pytest.mark.parametrize("flags", [
    ["--experts=4"],
    ["--moe", "--experts=0"],
])
def test_preview_rejects_conflicting_expert_count(flags):
    args = training_cli.base_parser().parse_args(flags)
    with pytest.raises(ValueError, match="--moe|experts"):
        preview_model(args, 128, "float32")


@pytest.mark.parametrize("flags, count", [
    ([], 0), (["--experts=0"], 0), (["--moe"], 8), (["--moe", "--experts=4"], 4),
])
def test_preview_and_direct_scale_reference_agree(flags, count):
    args = training_cli.base_parser().parse_args([
        "--depth=4", "--aspect-ratio=32", "--head-dim=32", "--attention=mha",
        "--embedding-precision=C", "--ffn-activation=swiglu", *flags])
    preview = preview_model(args, 128, "float32")
    reference = build_model_meta(args, 12, "mha", 128, "float32", aspect_ratio=32)
    assert preview.config.experts == reference.config.experts == count


@pytest.mark.parametrize("latent, expected", [(512, 768), (768, 896), (1024, 1152)])
def test_deep_latent_does_not_break_d12_reference(latent, expected):
    args = training_cli.base_parser().parse_args([
        "--depth=32", "--aspect-ratio=64", "--head-dim=128", "--attention=mha",
        "--moe", "--experts=4", "--ffn-activation=swiglu", "--embedding-precision=C",
        f"--expert-latent-dim={latent}"])
    target = preview_model(args, 128, "float32")
    ref = build_model_meta(args, 12, "mha", 128, "float32", aspect_ratio=64)
    assert ref.config.n_embd == expected == ref.config.n_head * 128 == ref.config.n_kv_head * 128
    assert target.config.n_embd == 2048
    assert ref.config.expert_latent_dim == target.config.expert_latent_dim == latent
    assert ref.config.expert_hidden_dim == target.config.expert_hidden_dim
    args.expert_latent_dim = 2048
    with pytest.raises(ValueError, match="expert_latent_dim"):
        preview_model(args, 128, "float32")


def test_fixed_latent_ablation_retains_shared_and_expert_ffn_widths():
    from nanochat.training_routes.experts import expert_widths

    args = training_cli.base_parser().parse_args([
        "--depth=4", "--aspect-ratio=32", "--head-dim=32", "--attention=mha",
        "--moe", "--experts=4", "--expert-top-k=2", "--shared-expert",
        "--expert-hidden-dim=128", "--shared-expert-hidden-dim=96",
    ])
    for latent in (None, 64, 32):
        args.expert_latent_dim = latent
        actual = expert_widths(preview_model(args, 128, "float32"))
        assert actual == dict(router_input_dim=128, routed_input_dim=latent or 128,
                              expert_hidden_dim=128, shared_expert_hidden_dim=96)
    args.expert_hidden_dim = None
    with pytest.warns(UserWarning, match="automatic expert_hidden_dim"):
        preview_model(args, 128, "float32")
    for invalid in (-1, 0, 128):
        args.expert_latent_dim = invalid
        with pytest.raises(ValueError, match="expert_latent_dim"):
            preview_model(args, 128, "float32")


def test_backward_diagnostics_do_not_count_routes_twice():
    model = GPT(GPTConfig(sequence_len=8, n_embd=32, n_head=4, n_kv_head=4, n_layer=2,
                          vocab_size=64, experts=4, expert_top_k=2, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    tok = SimpleNamespace(encode=lambda _: [1, 2, 3, 4, 5])
    rows = [{"text": "abcde"}]
    expected = diagnose(model, tok, rows, gradients=True)
    actual = diagnose(model, tok, rows, gradients=True)
    for item in actual["all"].values():
        assert item["tokens"] == 4 and sum(item["counts"]) == 8
    assert actual == expected
    assert model.training and all(p.grad is None for p in model.parameters())


def test_diagnostic_preserves_in_progress_bias_counts():
    model = GPT(GPTConfig(sequence_len=8, n_embd=32, n_head=4, n_kv_head=4, n_layer=3,
                          vocab_size=64, experts=4, expert_top_k=2, compute_dtype="float32",
                          router_bias_rate=.02))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    layers = [block.mlp for block in model.transformer.h]
    counts = torch.arange(4)
    layers[1].pending_counts = counts
    tok = SimpleNamespace(encode=lambda _: [1, 2, 3, 4, 5])
    diagnose(model, tok, [{"text": "abcde"}], gradients=True)
    assert layers[0].pending_counts is None and layers[2].pending_counts is None
    assert layers[1].pending_counts is counts and torch.equal(counts, torch.arange(4))


def test_expert_parallel_base_reports_global_parameters(tmp_path):
    _make_tokenizer(tmp_path / "tokenizer")
    data = tmp_path / "data"
    for split, offset in [("train", 0), ("val", 100)]:
        _write_shard(data / split / "tiny.parquet", offset=offset)
    result_file = tmp_path / "result.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NANOCHAT_BASE_DIR=str(tmp_path),
               NANOCHAT_OFFLINE="1", OMP_NUM_THREADS="1", WANDB_MODE="disabled",
               NANOCHAT_TRIAL_RESULT=str(result_file), TORCH_COMPILE_DISABLE="1")
    flags = ["--device-type=cpu", "--compute-dtype=float32", "--attention-backend=sdpa",
             "--depth=1", "--aspect-ratio=32", "--head-dim=32", "--attention=mha",
             "--window-pattern=L", "--max-seq-len=8", "--ffn-align=32", "--moe", "--experts=4",
             "--expert-parallel", "--device-batch-size=1", "--total-batch-size=16",
             "--num-iterations=1", "--packing-buffer-size=4", "--eval-every=1",
             "--eval-tokens=16", "--core-metric-every=-1", "--sample-every=-1",
             "--save-every=1", "--model-tag=ep", f"--dataset-path={data}"]
    proc = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                           "--nproc-per-node=2", "-m", "scripts.base_train", *flags],
                          env=env, cwd=Path(training_cli.__file__).resolve().parents[1],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(result_file.read_text())
    state, _, _ = load_checkpoint(tmp_path / "base_checkpoints/ep", 1, torch.device("cpu"))
    assert result["params"] == sum(p.numel() for p in state.values())
