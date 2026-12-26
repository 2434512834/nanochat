"""Check optimizer ablations against PyTorch and the real BASE → SFT path."""

from copy import deepcopy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.decay import (
    base_optimizer_lineage, is_matrix_group, safe_matrix_decay,
)
from nanochat.training_routes.mtp import freeze_auxiliary_decoder
from scripts.training_cli import base_parser


def _model(**options):
    model = GPT(GPTConfig(
        sequence_len=64, vocab_size=256, n_layer=1, n_head=1, n_kv_head=1,
        n_embd=64, ffn_hidden_dim=128, window_pattern="L",
        embedding_precision="C", compute_dtype="float32", **options,
    ))
    model.init_weights()
    return model


def test_adamw_preserves_buckets_and_matches_torch():
    assert base_parser().parse_args([]).matrix_optimizer == "muon"
    model = _model()
    mixed = model.setup_optimizer()
    opt = model.setup_optimizer(matrix_optimizer="adamw", matrix_lr=0.001, weight_decay=0.1)
    assert {group["kind"] for group in mixed.param_groups} == {"adamw", "muon"}
    assert {group["kind"] for group in opt.param_groups} == {"adamw"}
    for before, after in zip(mixed.param_groups, opt.param_groups, strict=True):
        assert list(map(id, before["params"])) == list(map(id, after["params"]))
        assert is_matrix_group(after) == (before["kind"] == "muon")
        if not is_matrix_group(after):
            assert before == after
    assigned = [p for group in opt.param_groups for p in group["params"]]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == {p for p in model.parameters() if p.requires_grad}
    target = next(group["params"][0] for group in opt.param_groups if is_matrix_group(group))
    expected = torch.nn.Parameter(target.detach().clone())
    ref = torch.optim.AdamW(
        [expected], lr=0.001, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False,
    )
    for grad in (0.125, -0.25):
        for param in assigned:
            param.grad = torch.full_like(param, grad)
        expected.grad = target.grad.clone()
        opt.step()
        ref.step()
        torch.testing.assert_close(target, expected, atol=1e-7, rtol=2e-6)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(opt.state[target][key], ref.state[expected][key])
    assert opt.state[target]["step"] == 2
    saved = deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="group kind"):
        mixed.load_state_dict(saved)
    next(group for group in saved["param_groups"] if is_matrix_group(group)).pop("matrix")
    with pytest.raises(ValueError, match="matrix group role"):
        opt.load_state_dict(saved)


def test_matrix_decay_and_unsupported_options():
    model = _model()
    opt = model.setup_optimizer(matrix_optimizer="adamw", matrix_lr=0.001)
    assert safe_matrix_decay(opt.param_groups, 2000.0, 0.1, 1.0) == 0.1
    with pytest.raises(ValueError, match="Unsafe"):
        safe_matrix_decay(opt.param_groups, 2000.0, 0.1, 1.0, resume=True)
    with pytest.raises(ValueError, match="matrix_optimizer"):
        model.setup_optimizer(matrix_optimizer="unknown")
    for option in (dict(gdn_qkv_split="head"), dict(muon_ns_steps=8)):
        with pytest.raises(ValueError, match="matrix-optimizer=muon"):
            model.setup_optimizer(matrix_optimizer="adamw", **option)
    model.expert_parallel = True
    with pytest.raises(ValueError, match="Expert parallelism"):
        model.setup_optimizer(matrix_optimizer="adamw")


def test_adamw_mtp_freeze_discards_only_auxiliary_state():
    model = _model(mtp_attention=True)
    opt = model.setup_optimizer(matrix_optimizer="adamw")
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    opt.step()
    frozen = set(model.mtp_layer.parameters())
    expected = set(opt.state) - frozen
    assert frozen.issubset(opt.state)
    freeze_auxiliary_decoder(model, opt)
    assert all(not p.requires_grad for p in frozen)
    assert set(opt.state) == expected
    assert {p for group in opt.param_groups for p in group["params"]} == expected
    opt.load_state_dict(opt.state_dict(), require_initialized=True)


def test_adamw_resume_trajectory_and_sft_inheritance(tmp_path):
    from test_base_signal_resume import _assert_same_state, _make_tokenizer, _run_training, _write_shard
    from test_sft_trajectory import _run

    data = tmp_path / "base_data"
    _write_shard(data / "train" / "sample.parquet", offset=0)
    _write_shard(data / "val" / "sample.parquet", offset=100)
    full, part = tmp_path / "full", tmp_path / "part"
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=64", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1", "--independent-documents",
        "--total-batch-size=64", "--num-iterations=2", "--packing-buffer-size=4",
        "--eval-every=1", "--eval-tokens=64", "--core-metric-every=-1",
        "--sample-every=-1", "--save-every=1", "--model-tag=trajectory",
        f"--dataset-path={data}", "--warmup-steps=0", "--matrix-lr=0.001",
        "--weight-decay=0.001",
    ]
    for root in (full, part):
        _make_tokenizer(root / "tokenizer")
        result = _run_training([*args, "--matrix-optimizer=adamw"], base_dir=root, send_signal=root == part)
        assert result.returncode == 0, result.stdout + result.stderr
    resume = [*args, "--resume-from-step=1"]
    conflict = _run_training([*resume, "--matrix-optimizer=muon"], base_dir=part, send_signal=False)
    assert conflict.returncode != 0 and "--matrix-optimizer conflicts" in conflict.stderr
    result = _run_training(resume, base_dir=part, send_signal=False)
    assert result.returncode == 0, result.stdout + result.stderr
    reference, restored = [
        load_checkpoint_with_tokenizer(root / "base_checkpoints" / "trajectory", 2,
                                       torch.device("cpu"), load_optimizer=True)
        for root in (full, part)
    ]
    _assert_same_state(restored[:2], reference[:2])
    _, state, meta, _ = restored
    schedule = meta["training_schedule"]
    assert schedule["matrix_optimizer"] == "adamw"
    assert base_optimizer_lineage(meta)["base_optimizer"]["user_config"]["matrix_optimizer"] == "adamw"
    matrices = [group for group in state["param_groups"] if is_matrix_group(group)]
    assert matrices and all(group["kind"] == "adamw" for group in state["param_groups"])
    for group in matrices:
        assert group["weight_decay"] == pytest.approx(schedule["effective_adamw_decay"] * 0.5)

    dataset = tmp_path / "sft_data"
    for split in ("train", "val"):
        folder = dataset / split
        folder.mkdir(parents=True)
        rows = [{"text": f"{split} text {i}", "turns": [f"{split} question {i}", f"answer {i}"]}
                for i in range(16)]
        pq.write_table(pa.Table.from_pylist(rows), folder / "tiny.parquet", row_group_size=4)
    sft = _run([
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
        "--model-step=2", f"--sft-dataset-path={dataset}",
        "--max-seq-len=64", "--device-batch-size=1", "--total-batch-size=64",
        "--num-iterations=1", "--eval-every=-1", "--eval-tokens=64",
        "--chatcore-every=-1", "--save-every=1", "--load-optimizer=1",
        "--matrix-lr=0.004", "--init-lr-frac=0.5", "--min-val-examples=1",
        "--min-val-targets=1", "--min-val-task-examples=1",
    ], part)
    assert sft.returncode == 0, sft.stdout + sft.stderr
    _, state, meta, _ = load_checkpoint_with_tokenizer(
        part / "chatsft_checkpoints" / "trajectory", 1, torch.device("cpu"), load_optimizer=True,
    )
    assert meta["sft_resume"]["config"]["matrix_optimizer"] == "adamw"
    assert all(group["kind"] == "adamw" for group in state["param_groups"])
    assert all(item["step"] == 3 for item in state["state"].values())
    assert any(is_matrix_group(group) for group in state["param_groups"])
    for group in state["param_groups"]:
        if is_matrix_group(group):
            assert group["initial_lr"] == pytest.approx(0.002)
