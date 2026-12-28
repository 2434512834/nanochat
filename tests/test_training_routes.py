from types import SimpleNamespace
import random

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.advantages import group_advantages
from nanochat.training_routes.chunked_loss import projected_loss
from nanochat.training_routes.recompute import configure_memory
from nanochat.training_routes.sampling import prepare_datasets, draw
from nanochat.training_routes.decay import decay_fraction
from nanochat.training_routes.distillation import kd_loss
from nanochat.training_routes.preference import preference_loss


@pytest.mark.parametrize("route", ["block", "alternate", "mlp"])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_gradients(route, reduction):
    torch.manual_seed(123)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=3, n_head=4,
                          n_kv_head=2, n_embd=32, window_pattern="L", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    x = torch.randint(32, (2, 8))
    y = x.roll(-1, 1)
    y[0, :5] = -1

    def run():
        model.zero_grad()
        loss = model(x, y, loss_reduction=reduction)
        loss.sum().backward()
        return loss.detach(), [p.grad for p in model.parameters()]

    expected = run()
    configure_memory(model, SimpleNamespace(recompute=route, loss_chunk_size=5))
    torch.testing.assert_close(run(), expected, atol=2e-5, rtol=1e-4)
    y.fill_(-1)
    assert run()[0].sum() == 0


@pytest.mark.parametrize("micro", [1, 2, 4, 8, 16])
def test_token_weighted_accumulation_against_dense_double(micro):
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(16, 7, 16, generator=rng)
    w = torch.randn(23, 16, generator=rng)
    y = torch.randint(23, (16, 7), generator=rng)
    y[torch.arange(7)[None, :] >= torch.arange(16)[:, None] % 8] = -1
    ref = w.double().requires_grad_()
    logits = torch.nn.functional.linear(x.double(), ref)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1).backward()
    w.requires_grad_()
    count = y.ne(-1).sum()
    for states, labels in zip(x.split(micro), y.split(micro), strict=True):
        total = projected_loss(lambda z: torch.nn.functional.linear(z, w), states, labels, 5, "sum")
        (total / count).backward()
    torch.testing.assert_close(w.grad.double(), ref.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("method", ["forward", "reverse", "topk"])
def test_distill(method):
    args = SimpleNamespace(kd_loss=method, temperature=2, teacher_top_k=3, soft_weight=0.5)
    student = torch.randn(1, 2, 6, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    kd_loss(student, teacher, torch.tensor([[-100, 1]]), args).backward()
    assert teacher.grad is None and not student.grad[0, 0].any()
    assert student.grad[0, 1].isfinite().all() and student.grad[0, 1].any()


@pytest.mark.parametrize("method", ["forward", "reverse", "topk"])
def test_distill_all_ignored(method):
    args = SimpleNamespace(kd_loss=method, temperature=2, teacher_top_k=3, soft_weight=0.5)
    student = torch.randn(2, 3, 6, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    loss = kd_loss(student, teacher, torch.full((2, 3), -100), args)
    assert loss.dtype == torch.float32 and loss.item() == 0
    loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))
    assert teacher.grad is None


@pytest.mark.parametrize("method", ["dpo", "ipo", "simpo"])
def test_preference(method):
    scores = torch.tensor([-2., -2.], requires_grad=True)
    loss, _ = preference_loss(method, scores, scores.detach(), .2, torch.ones(2), .5)
    loss.backward()
    assert scores.grad[0] < 0 < scores.grad[1]


def test_policies():
    for method in ("linear", "cosine", "sqrt"):
        assert [decay_fraction(method, r) for r in (1, 0)] == [1, 0]
    for method, scale in (("center", .5), ("grpo", 1.), ("rloo", 1.)):
        assert group_advantages(torch.tensor([0., 1.]), method).tolist() == [-scale, scale]
        assert not group_advantages(torch.ones(3), method).any()
    a, b = (([1], [2]),), (([1, 2], [2, 3]),)
    args = SimpleNamespace(data_guard="dedup", sampler="length", initial_fraction=.25,
                           steps=3, hard_candidates=2)
    data = [b, a, a]
    prepare_datasets({"train": data}, [], args)
    assert data == [a, b]
    assert draw(data, random.Random(1), args, 1, None) == a
    args.sampler = "hard"
    assert draw(data, random.Random(1), args, 1, lambda e: (torch.tensor(len(e[0][0])), None)) == b
    with pytest.raises(ValueError, match="leakage"):
        prepare_datasets({"train": data}, [[b]], args)


@pytest.mark.parametrize("mode,k", [("ntk", 1), ("linear", 2)])
def test_expert_training(mode, k):
    from nanochat.model_config import bind_model_config, parse_model_config
    config = GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=4,
                       n_kv_head=2, n_embd=32, compute_dtype="float32",
                       experts=3, expert_top_k=k, shared_expert=True, rope_mode=mode, rope_factor=2.)
    assert parse_model_config(bind_model_config(config), require_digest=True) == config
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model.num_scaling_params()
    model.estimate_flops()
    x = torch.randint(32, (2, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(x, x)
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    assert model.transformer.h[0].mlp.router.weight.grad.abs().sum() > 0


def test_mtp_boundaries():
    from nanochat.training_routes.mtp import future_labels
    labels = torch.tensor([[1, 2, 3, 0, 4, -1, 6, 7]])
    first, second = future_labels(labels, 2, 0)
    assert first.tolist() == [[2, 3, -1, -1, -1, -1, 7]]
    assert second.tolist() == [[3, -1, -1, -1, -1, -1]]
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=4,
                          n_kv_head=2, n_embd=32, compute_dtype="float32", mtp_attention=True))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    x = labels.clamp_min(0)
    model.loss_chunk_size = 3
    base = model(x, labels, loss_reduction="sum")
    loss = model(x, labels, loss_reduction="sum", mtp_depth=2, mtp_bos=0)
    assert loss > base
    loss.backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()


def test_host_optimizer_resume():
    from nanochat.training_routes.stage_optimizer import CPUAdamW
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.bfloat16))
    opt = CPUAdamW([p], .003)
    p.grad = torch.ones_like(p)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    restored = CPUAdamW([q], .003)
    import copy
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    q.grad = torch.ones_like(q)
    opt.step()
    restored.step()
    torch.testing.assert_close(opt.masters, restored.masters, rtol=0, atol=0)


def test_base_joint_routes(tmp_path):
    from test_base_signal_resume import _make_tokenizer, _write_shard, _run_training
    from nanochat.checkpoint_manager import build_model

    base = tmp_path / "base"
    data = tmp_path / "dataset"
    _make_tokenizer(base / "tokenizer")
    _write_shard(data / "train" / "tiny.parquet", offset=0)
    _write_shard(data / "val" / "tiny.parquet", offset=100)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--total-batch-size=8", "--num-iterations=2", "--packing-buffer-size=4",
        "--eval-every=-1", "--eval-tokens=0", "--core-metric-every=-1", "--sample-every=-1",
        "--save-every=1", "--model-tag=routes", f"--dataset-path={data}",
    ]
    options = ["--experts=3", "--expert-top-k=2", "--shared-expert", "--rope-mode=linear",
               "--router-balance=.01", "--router-z-loss=.001",
               "--rope-factor=2", "--mtp-depth=1", "--loss-chunk-size=4", "--recompute=block",
               "--lr-decay=cosine"]
    first = _run_training(args + options, base_dir=base, send_signal=True)
    assert first.returncode == 0, first.stdout + first.stderr
    last = _run_training(args + ["--resume-from-step=1"], base_dir=base, send_signal=False)
    assert last.returncode == 0, last.stdout + last.stderr
    model, _, meta = build_model(base / "base_checkpoints" / "routes", 2, torch.device("cpu"), "eval")
    assert model.config.experts == 3 and model.config.rope_factor == 2
    assert meta["user_config"]["mtp_depth"] == 1
    assert model.config.mtp_attention is True


@pytest.mark.parametrize("route", ["ipo", "simpo", "reverse", "topk"])
def test_stage_algorithm_checkpoint(tmp_path, monkeypatch, route):
    import json
    import sys
    from nanochat.checkpoint_manager import save_checkpoint, build_model
    from nanochat.model_config import bind_model_config
    from scripts.stage_train import main
    from test_checkpoint_manager import make_tokenizer, small_config

    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    source, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    mode = "dpo" if route in ("ipo", "simpo") else "distill"
    argv = [mode, "--source-dir", str(source), "--source-step", "0", "--output-dir", str(out),
            "--device", "cpu", "--steps", "2", "--optimizer", "cpu-adamw", "--sampler", "hard",
            "--recompute", "mlp", "--data-guard", "reject"]
    if mode == "dpo":
        argv += ["--preference", route]
    else:
        argv += ["--teacher-dir", str(source), "--teacher-step", "0", "--kd-loss", route]
    for split in ("train", "validation"):
        path = tmp_path / split
        rows = []
        for prompt in (split, split + "2"):
            row = ({"prompt": prompt, "chosen": "a", "rejected": "b"} if mode == "dpo"
                   else {"messages": [{"role": "user", "content": prompt},
                                      {"role": "assistant", "content": "a"}]})
            rows.append(json.dumps(row))
        path.write_text("\n".join(rows), encoding="utf8")
        argv += ["--" + split, str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    main(mode)
    updated, _, meta = build_model(out, 2, torch.device("cpu"), "eval")
    assert not torch.equal(updated.lm_head.weight, model.lm_head.weight)
    record = meta["stage_training"]
    assert record["settings"]["preference" if mode == "dpo" else "kd_loss"] == route
    assert (record["reference"] is None) == (route == "simpo")
