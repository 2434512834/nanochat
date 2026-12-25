"""Regressions for the training integrity review. Use the real training entry points where possible."""

import math
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import KVCache
from nanochat.gpt import GPT
from nanochat.model_config import RoPEConfig, bind_model_config, parse_model_config
from nanochat.optim import MuonAdamW
from nanochat.training_routes.admission import parse_training_row, read_jsonl_snapshot
from nanochat.training_routes.decay import base_lr_multiplier, scaled_lr
from nanochat.training_routes.update_watch import watch_updates
from scripts import formal_plan, rlvr_train, training_cycle
from scripts.chat_sft_core import peak_learning_rates
from scripts.training_cli import base_parser, lr_phases, validate_base_lr

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


def config(tok):
    return replace(
        small_config(tok),
        n_layer=4,
        qsa_budget=4,
        qsa_rope_type="mrope",
        compute_dtype="float32",
        position=RoPEConfig(initial_max_position=2, max_position_embeddings=16),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_three_axis_lookup_forward_backward_and_cache(device):
    model = GPT(config(make_tokenizer())).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    # Activate zero-initialized residual outputs so the rotation affects logits.
    with torch.no_grad():
        for layer in model.transformer.h:
            if hasattr(layer.attn, "index_q"):
                layer.attn.c_proj.weight.normal_(std=0.1)
    tokens = torch.arange(1, 13, device=device).reshape(2, 6)
    axes = torch.arange(6, device=device).expand(2, 3, -1).transpose(1, 2)
    pos = axes.clone()
    pos[0, 2, 1] = 9
    pos[1, 4, 2] = 15
    with torch.inference_mode():
        tables = model._mrope_tables(pos, tokens, 6)
        for actual, table in zip(tables, (model.cos, model.sin), strict=True):
            for i in range(actual.size(-1)):
                torch.testing.assert_close(
                    actual[:, :, 0, i], table[0, pos[..., i % 3], 0, i], rtol=0, atol=0
                )
        ordinary = model(tokens)
        torch.testing.assert_close(
            model(tokens, mrope_position_ids=axes), ordinary, rtol=0, atol=0
        )
        full = model(tokens, mrope_position_ids=pos)
        assert not torch.equal(full, ordinary)
        cache = KVCache(
            2, 1, 8, 32, 4, device, torch.float32, **model.kv_cache_options()
        )
        parts = [
            model(tokens[:, i:j], kv_cache=cache, mrope_position_ids=pos[:, i:j])
            for i, j in ((0, 2), (2, 5), (5, 6))
        ]
        torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-4, atol=2e-5)
    model.train()
    model(tokens, targets=tokens, mrope_position_ids=pos.int()).backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters()
    )


def test_mrope_checkpoint_compatibility_and_rejection(tmp_path):
    tok = make_tokenizer()
    base = small_config(tok)
    old = bind_model_config(base)
    assert "qsa_rope_type" not in old["model_config"]
    assert bind_model_config(parse_model_config(old, require_digest=True)) == old
    cfg = config(tok)
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(
        tmp_path, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok
    )
    restored, _, _ = build_model(tmp_path, 0, torch.device("cpu"), "eval")
    assert restored.config.qsa_rope_type == "mrope"
    idx = torch.tensor([[1, 2]])
    pos = torch.tensor([[[0, 1, 2], [12, 13, 14]]])
    torch.testing.assert_close(
        restored(idx, mrope_position_ids=pos),
        model.eval()(idx, mrope_position_ids=pos),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="qsa_rope_type"):
        GPT(base)(idx, mrope_position_ids=pos)
    with pytest.raises(ValueError, match="mrope"):
        GPT(replace(base, qsa_rope_type="mrope"))
    with pytest.raises(TypeError, match="integer"):
        restored(idx, mrope_position_ids=pos.float())
    with pytest.raises(ValueError, match="shape"):
        restored(idx, mrope_position_ids=pos[..., :2])
    with pytest.raises(ValueError, match="conflict"):
        restored(
            idx, mrope_position_ids=pos, document_ids=idx, reset_document_positions=True
        )


@pytest.mark.parametrize("decay", ["linear", "cosine", "sqrt"])
@pytest.mark.parametrize("legacy", [False, True])
def test_schedule_inactive_groups_and_retries(decay, legacy):
    args = SimpleNamespace(
        lr_phases=None,
        warmup_steps=5,
        warmdown_ratio=0.4,
        final_lr_frac=0.01,
        lr_decay=decay,
    )
    rates = [0.0, 1e-3, 0.01]
    validate_base_lr(args, 20, rates, legacy=legacy)
    with pytest.raises(ValueError, match="learning rate"):
        validate_base_lr(args, 20, [*rates, 2e-38], legacy=legacy)
    with pytest.raises(ValueError, match="learning rate"):
        peak_learning_rates([{"initial_lr": x} for x in [*rates, 1e-44]])
    with pytest.raises(ValueError, match="learning rate"):
        scaled_lr(1e-300, 1e-300)
    args.lr_phases = [[0, 1.0], [1, 1e-42]]
    with pytest.raises(ValueError, match="learning rate"):
        validate_base_lr(args, 11, rates)
    assert scaled_lr(0, 10) == scaled_lr(1, 0) == 0


def test_positive_input_never_becomes_a_frozen_group():
    parser = base_parser()
    assert parser.parse_args(["--matrix-lr=0e-999"]).matrix_lr == 0
    for text in ("5e-324", "1e-999"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--matrix-lr=" + text])
        with pytest.raises(ValueError, match="learning rate"):
            lr_phases("[[0, 1], [1, " + text + "]]")


def optimizer_for(p, q):
    return MuonAdamW(
        [
            {
                "kind": "adamw",
                "params": [p],
                "lr": 0.01,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "kind": "muon",
                "params": [q],
                "lr": 0.02,
                "momentum": 0.95,
                "beta2": 0.9,
                "ns_steps": 5,
                "weight_decay": 0.0,
                "use_bf16": True,
            },
        ]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad_group", [0, 1])
@pytest.mark.parametrize("bad", [1e-80, 1e-44, 1e-39])
def test_late_group_underflow_atomic(device, bad_group, bad):
    p, q = [torch.nn.Parameter(torch.eye(8, device=device)) for _ in range(2)]
    opt = optimizer_for(p, q)
    opt.param_groups[bad_group]["lr"] = bad
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    with pytest.raises(ValueError, match="learning rate"):
        opt.step()
    assert not opt.state and opt.last_step_stats is None
    assert all(torch.equal(x, torch.eye(8, device=device)) for x in (p, q))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,rate", [(torch.bfloat16, 1e-5), (torch.float32, 1e-12)])
def test_silent_rounding_is_reported_only_for_active_groups(device, dtype, rate):
    p, q = [
        torch.nn.Parameter(torch.ones(8, 8, device=device, dtype=dtype))
        for _ in range(2)
    ]
    opt = optimizer_for(p, q)
    watch_updates(opt)
    opt.param_groups[0]["lr"] = rate
    opt.param_groups[1]["lr"] = 0
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    with pytest.warns(
        RuntimeWarning, match="group 0.*no sampled parameter change"
    ) as alerts:
        opt.step()
    assert len([w for w in alerts if w.category is RuntimeWarning]) == 1
    assert opt.state[p]["step"] == 1 and torch.count_nonzero(opt.state[p]["exp_avg_sq"])
    assert p.eq(1).all() and q.eq(1).all()


@pytest.mark.parametrize("device", DEVICES)
def test_warmup_decay_accumulation_and_resume(device, tmp_path):
    from copy import deepcopy

    def fresh():
        p, q = [torch.nn.Parameter(torch.eye(8, device=device)) for _ in range(2)]
        opt = optimizer_for(p, q)
        watch_updates(opt)
        return p, q, opt

    def run(arm, i):
        p, q, opt = arm
        factor = base_lr_multiplier(i, 8, 3, 0.5, 0.1, "cosine")
        opt.zero_grad(set_to_none=True)
        for g, rate in zip(opt.param_groups, (0.01, 0.02), strict=True):
            g["lr"] = scaled_lr(rate, factor)
        for _ in range(4):
            ((p.float().trace() + q.float().trace()) / 4).backward()
        saved = [v.detach().clone() for v in (p, q)]
        assert all(torch.equal(v.grad, torch.eye(8, device=device)) for v in (p, q))
        opt.step()
        assert all(
            torch.isfinite(w).all() and not torch.equal(v, w)
            for v, w in zip(saved, (p, q), strict=True)
        )
        assert opt.state[p]["step"] == i + 1
        assert (
            opt.state[p]["exp_avg"].isfinite().all()
            and opt.state[p]["exp_avg_sq"].sum() > 0
        )
        assert opt.state[q]["momentum_buffer"].abs().sum() > 0
        return deepcopy(opt.state_dict())

    a, b = fresh(), fresh()
    for i in range(8):
        if i == 4:
            path = tmp_path / "optimizer.pt"
            torch.save((b[0].detach(), b[1].detach(), b[2].state_dict()), path)
            saved = torch.load(path, weights_only=True)
            b = fresh()
            with torch.no_grad():
                b[0].copy_(saved[0])
                b[1].copy_(saved[1])
            b[2].load_state_dict(saved[2], require_initialized=True)
        left, right = run(a, i), run(b, i)
        assert left["param_groups"] == right["param_groups"]
        torch.testing.assert_close(left["state"], right["state"], rtol=0, atol=0)
        torch.testing.assert_close(a[:2], b[:2], rtol=0, atol=0)


@pytest.mark.parametrize(
    "value",
    [
        -math.inf,
        -1e308,
        1e308,
        math.nextafter(1.0, 2.0),
        -5e-324,
        10**400,
        None,
        True,
        "0.5",
    ],
)
def test_reward_rejects_unbounded_value(value):
    tok = make_tokenizer()
    end = tok.encode_special("<|assistant_end|>")
    model = SimpleNamespace(generate=lambda *a, **kw: iter(tok.encode("x") + [end]))
    args = SimpleNamespace(
        group_size=2, reply_budget=4, verifier="exact", advantage="grpo"
    )
    with pytest.raises(ValueError, match="reward"):
        rlvr_train.rollout(
            model, tok, [([81, 121], [121, end])], Random(7), 32, args, lambda *_: value
        )


@pytest.mark.parametrize(
    "source",
    ["runs/formal_cycle.json", "runs/mid_training.json", "eval/strict_policy.json"],
)
def test_formal_duplicate_keys_rejected(monkeypatch, source):
    read = Path.read_bytes

    def changed(path):
        return b'{"nested":{"rate":1,"rate":2}}' if path == Path(source) else read(path)

    monkeypatch.setattr(Path, "read_bytes", changed)
    monkeypatch.setattr(Path, "read_text", lambda path, **kw: changed(path).decode())
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        formal_plan.compile_recipe(32, "dsa", 0, compute_dtype="bfloat16")


def test_formal_plan_pins_policy_during_validation(monkeypatch):
    original = Path.read_bytes
    count = 0

    def read(path):
        nonlocal count
        if path == Path("eval/strict_policy.json"):
            count += 1
            if count > 1:
                return b'{"changed":true}'
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    spec, _ = formal_plan.compile_recipe(32, "dsa", 0, compute_dtype="bfloat16")
    training_cycle.validate(spec)
    assert spec["strict_policy"] == parse_training_row(
        original(Path("eval/strict_policy.json"))
    )
    assert count == 1


def test_cached_json_decoder_physical_rows_and_invalid_numbers():
    raw = '{"text":"a\u2028b\u0085c"}\r\n\r{"text":"\\n"}\n'.encode()
    assert list(read_jsonl_snapshot(raw, "x", skip_blank=True)) == [
        {"text": "a\u2028b\u0085c"},
        {"text": "\n"},
    ]
    for value in ["1e999", "-Infinity", "NaN"]:
        with pytest.raises(ValueError, match="finite"):
            parse_training_row('{"a":' + value + "}")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_training_row('{"x":0,"x":1}')
