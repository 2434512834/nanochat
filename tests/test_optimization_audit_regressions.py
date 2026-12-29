"""Short Base plans, profile-specific logits and post-training optimizer state."""
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import detect, runtime
from nanochat.optim import MuonAdamW
from nanochat.training_routes.decay import safe_muon_decay
from nanochat.training_routes.mtp import freeze_auxiliary_decoder
from nanochat.training_routes.parallel import StageGroup
from nanochat.training_routes.stage_optimizer import make_optimizer
from scripts.training_cli import base_parser


def _model(**kwargs):
    cfg = GPTConfig(sequence_len=16, vocab_size=128, n_layer=2, n_head=2,
                    n_kv_head=1, n_embd=64, ffn_hidden_dim=256,
                    compute_dtype="float32", **kwargs)
    model = GPT(cfg)
    model.init_weights()
    return model


def test_short_plan_decay_is_bounded_and_resume_preserves_coefficient():
    p = torch.nn.Parameter(torch.ones(16, 4))
    lr = .02 / 32
    opt = MuonAdamW([dict(kind="muon", params=[p], lr=lr / 2, initial_lr=lr,
                          momentum=.85, ns_steps=5, beta2=.9, weight_decay=3999.744)])
    p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError, match="invalid learning rate or weight decay"):
        opt.step()
    assert not opt.state and torch.equal(p, torch.ones_like(p))
    selected = safe_muon_decay(opt.param_groups, 3999.744, .28 / 32, 1.)
    assert selected == .28 / 32
    assert safe_muon_decay(opt.param_groups, selected, .28, 1., resume=True) == selected
    assert safe_muon_decay(opt.param_groups, .1, .28, 1.) == .1
    with pytest.raises(ValueError, match="Unsafe Muon"):
        safe_muon_decay(opt.param_groups, 3999.744, .28, 1., resume=True)
    opt.param_groups[0]["weight_decay"] = selected
    opt.step()
    torch.testing.assert_close(p, torch.full_like(p, 1 - lr * selected))
    assert (p > 0).all() and (p < 1).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_qwen_profile_keeps_raw_logits_and_gradient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    m = GPT(GPTConfig(n_head=4, n_kv_head=4, n_embd=32, sequence_len=32, vocab_size=32,
                      compute_dtype="float32", n_layer=4, qsa_budget=8, qsa_index_dim=8,
                      qsa_rope_dim=4, ffn_activation="swiglu", text_profile="qwen4", attention_layout="grouped-qsa")).to(device)
    m.init_weights()
    m.configure_attention_backend(torch.device(device), "sdpa")
    args = base_parser().parse_args(["--text-profile=qwen4", "--cuda-graph=off",
                                     "--compile-projection=off", "--compile-rmsnorm=off"])
    profile = detect.lookup("4060")
    report = runtime.configure(m, args, torch.device(device), False, profile)
    assert not report["fused_ce"] and report["switches"]["fused_ce"] == "off"
    x = torch.zeros(1, 1, 32, device=device, requires_grad=True)
    with torch.no_grad():
        x[..., 0] = 1
        m.lm_head.weight.zero_()
        m.lm_head.weight[0, 0], m.lm_head.weight[1, 0] = 20, 10
    y = torch.tensor([[1]], device=device)
    result = m._training_loss(x, y, "mean")
    reference = F.cross_entropy(m._project_logits(x).reshape(1, -1), y.flatten())
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(torch.autograd.grad(result, x)[0],
                               torch.autograd.grad(reference, x)[0])
    args.fused_ce = "on"
    with pytest.raises(ValueError, match="incompatible with qwen4"):
        runtime.configure(m, args, torch.device(device), False, profile)


def test_mtp_warm_start_and_primary_only_resume_keep_decoder_unchanged():
    torch.manual_seed(42)
    m = _model(mtp_attention=True)
    x = torch.arange(16)[None]
    opt = m.setup_optimizer(muon_ns_steps=8)
    m(x, x + 1, loss_reduction="sum", mtp_depth=1, mtp_bos=0).backward()
    opt.step()
    before = deepcopy(m.mtp_layer.state_dict())
    warm = m.setup_optimizer(muon_ns_steps=8)
    warm.load_state_dict(deepcopy(opt.state_dict()), allow_muon_precision_change=True)
    freeze_auxiliary_decoder(m, warm)
    m.zero_grad(set_to_none=True)
    m(x, x + 1).backward()
    warm.step()
    for name, value in m.mtp_layer.state_dict().items():
        assert torch.equal(value, before[name])
    resumed = _model(mtp_attention=True)
    resumed.load_state_dict(m.state_dict())
    restored = resumed.setup_optimizer(muon_ns_steps=8)
    freeze_auxiliary_decoder(resumed, restored)
    restored.load_state_dict(deepcopy(warm.state_dict()), require_initialized=True)
    for model, optimizer in ((m, warm), (resumed, restored)):
        model.zero_grad(set_to_none=True)
        model(x, x + 1).backward()
        optimizer.step()
    for a, b in zip(m.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("bad", ["nan", "missing", "step", "negative"])
def test_invalid_optimizer_values_rejected_before_live_state_change(bad):
    p = torch.nn.Parameter(torch.ones(4))
    opt = MuonAdamW([dict(kind="adamw", params=[p], lr=.01, betas=(.8, .95),
                          weight_decay=.01, eps=1e-10)])
    p.grad = torch.ones_like(p)
    opt.step()
    saved = deepcopy(opt.state_dict())
    state = saved["state"][0]
    if bad == "missing":
        saved["state"].clear()
    elif bad == "step":
        state["step"] = -1
    elif bad == "negative":
        state["exp_avg_sq"][0] = -1
    else:
        state["exp_avg"][0] = float("nan")
    old = opt.state[p]
    with pytest.raises(ValueError, match="checkpoint"):
        opt.load_state_dict(saved, require_initialized=True)
    assert opt.state[p] is old and torch.isfinite(old["exp_avg"]).all()


def test_partial_fp32_moments_are_valid_only_for_imports():
    table, other = (torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16)) for _ in range(2))
    opt = MuonAdamW([dict(kind="adamw", params=[table, other], lr=.01, betas=(.8, .95),
                          state_dtype="float32", weight_decay=.01, eps=1e-10)])
    saved = deepcopy(opt.state_dict())
    moment = torch.full((4,), 1.0001, dtype=torch.float32)
    saved["state"][0] = dict(step=1, exp_avg=moment, exp_avg_sq=moment.clone(),
                             master_version=1, master_dtype=table.dtype, master_weight=table.detach().float())
    opt.load_state_dict(saved)
    assert other not in opt.state
    assert torch.equal(opt.state[table]["exp_avg"], moment)
    before = opt.state[table]
    for change_precision in (False, True):
        with pytest.raises(ValueError, match="missing AdamW checkpoint step"):
            opt.load_state_dict(saved, require_initialized=True,
                                allow_muon_precision_change=change_precision)
        assert opt.state[table] is before
    saved["state"][0]["exp_avg_sq"][0] = -1
    with pytest.raises(ValueError, match="checkpoint exp_avg_sq"):
        opt.load_state_dict(saved)
    assert opt.state[table] is before


def test_fresh_stage_preserves_small_updates_to_bf16_source_table():
    model = _model()
    table = model.transformer.wte.to(torch.bfloat16)
    with torch.no_grad():
        table.weight.fill_(1)
    opt = make_optimizer(model, SimpleNamespace(lr=1e-5))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.zeros_like(parameter)
    table(torch.arange(model.config.vocab_size)).sum().backward()
    opt.step()
    assert table.weight.dtype == torch.float32 and (table.weight < 1).all()
    assert opt.state[table.weight]["exp_avg"].dtype == torch.float32
    resumed = _model()
    resumed_table = resumed.transformer.wte.to(torch.bfloat16)
    make_optimizer(resumed, SimpleNamespace(lr=1e-5, resume_step=1))
    assert resumed_table.weight.dtype == torch.float32


def _missing_gradient_worker(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        group = StageGroup.__new__(StageGroup)
        group.rank, group.size, group.device = rank, 2, torch.device("cpu")
        model = torch.nn.Linear(4, 4)
        model.weight.grad = torch.ones_like(model.weight)
        model.bias.grad = torch.ones_like(model.bias) if rank else None
        with pytest.raises(RuntimeError, match="Missing stage gradient"):
            group.sync_gradients(model)
        # Failure must precede the first gradient reduction on both ranks.
        assert torch.equal(model.weight.grad, torch.ones_like(model.weight))
        model.bias.grad = torch.ones_like(model.bias)
        group.sync_gradients(model)
        assert torch.equal(model.weight.grad, torch.full_like(model.weight, 2))
    finally:
        dist.destroy_process_group()


def test_stage_gradient_preflight_is_collective(tmp_path):
    torch.multiprocessing.spawn(_missing_gradient_worker,
                                args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
