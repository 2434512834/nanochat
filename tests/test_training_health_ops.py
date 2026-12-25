"""CPU fixtures for the opt-in health path. No model-quality evidence."""

import json
import math

import pytest
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_ops.health import TrainingHealth, require_finite_state, training_advice, validate_monitor_config


PROTOCOL = dict(tokenizer="test-tokenizer", evaluation_data="test-partition", mask="valid-targets",
                loss="target_ce", denominator="valid_targets", region="assistant",
                evaluation_protocol="sft_validation_v1")


@pytest.mark.parametrize("options,probe", [
    ({"n_kv_head": 2}, "gqa_group_size"),
    ({"dsa_top_k": 2}, "candidate_coverage"),
    ({"use_mla": True}, "kv_down.rms"),
    ({"attention_variant": "gdn"}, "rates.rms"),
])
def test_hooks_preserve_cpu_forward_backward_update_and_rng(options, probe):
    torch.manual_seed(42)
    cfg = dict(sequence_len=8, vocab_size=32, n_layer=2, n_head=4, n_kv_head=4,
               n_embd=32, compute_dtype="float32")
    model = GPT(GPTConfig(**(cfg | options)))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 1]])
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    rng = torch.get_rng_state()
    loss = model(tokens, tokens, document_ids=docs)
    loss.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    optimizer.step()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    expected_rng = torch.get_rng_state()
    model.load_state_dict(initial)
    optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    health = TrainingHealth(model, optimizer, dict(
        monitor_interval=1, activation_monitor=True, sample_tokens=6, sample_layers=[0],
        token_groups={"special": [1, 3]}, diagnostic_mode=True, record_histogram=True))
    health.begin(1)
    with health.forward():
        monitored = model(tokens, tokens, document_ids=docs)
    monitored.backward()
    assert torch.equal(loss, monitored)
    for name, p in model.named_parameters():
        if name in gradients:
            assert torch.equal(gradients[name], p.grad)
        else:
            assert p.grad is None
    health.before_step()
    optimizer.step()
    report = health.commit(1, monitored.item(), step_seconds=1., valid_targets=tokens.numel())
    assert torch.equal(expected_rng, torch.get_rng_state())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, expected[name])
    assert all(not m._forward_hooks for m in model.modules())
    sample = report["sample"]
    assert sample["embedding.special.row_norm"] > 0
    assert sample["logits.entropy"] > 0
    assert sample["layer.0.attention." + probe] >= 0
    assert "layer.1.residual.rms" not in sample
    if "dsa_top_k" in options:
        assert sample["layer.0.attention.candidate_coverage"] == pytest.approx(2 / 3)
    if "n_kv_head" in options:
        assert sample["layer.0.attention.gqa_group_size"] == 2
    assert report["metrics"]["sample_delta"] > 0
    json.dumps(report, allow_nan=False)


def _linear(config, **options):
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    return TrainingHealth(model, optimizer, config, **options)


def _commit(health, step, loss):
    health.begin(step)
    health.optimizer.zero_grad()
    health.model(torch.ones(1, 2)).sum().backward()
    health.before_step()
    health.optimizer.step()
    return health.commit(step, loss, step_seconds=1., valid_targets=1)


def test_retries_discard_snapshots_and_zero_initialization_is_explicit():
    health = _linear({"monitor_interval": 1})
    health.begin(1)
    health.before_step()
    with pytest.raises(RuntimeError, match="committed"):
        health.state_dict()
    with torch.no_grad():
        health.model.weight.zero_()
    report = _commit(health, 1, .8)
    assert report["sample"]["weight.zero_initial_sample"] == 1
    assert report["sample"]["weight.delta"] == pytest.approx(math.sqrt(2) / 4)
    assert report["sample"]["weight.update_ratio"] == pytest.approx(math.sqrt(2) / 4e-12)
    assert health.state_dict()["history"]["loss"]["recent"] == [.8]
    with pytest.raises(ValueError, match="Unexpected"):
        health.begin(1)


def test_validation_contract_eligibility_recovery_and_plateau():
    config = dict(plateau_patience=2, auto_lr=True, minimum_scores={"eos_rate": .95},
                  protected_skills=["task_accuracy.copy"], max_domain_drop=.02)
    health = _linear(config, protocol=PROTOCOL)
    initial = dict(bpb=1., eos_rate=.99, task_accuracy={"copy": .9}, protocol=PROTOCOL)
    assert not health.validation(0, initial)["promotion_candidate"]
    assert not health.validation(0, initial)["accepted"]
    _commit(health, 1, 2.)
    worse = dict(initial, bpb=1.2, target_ce=2.3, task_accuracy={"copy": .7})
    with pytest.raises(ValueError, match="dev/validation"):
        health.validation(1, dict(worse, split="sealed_test"))
    with pytest.raises(ValueError, match="Fixture"):
        health.validation(1, dict(worse, fixture=True))
    with pytest.raises(ValueError, match="protocol"):
        health.validation(1, dict(worse, protocol=dict(PROTOCOL, mask="different")))
    assert not health.validation(1, dict(worse, qualification={"accepted": False}))["accepted"]
    observed = health.validation(1, worse)
    assert observed["regressions"]["task_accuracy.copy"] == pytest.approx(-.2)
    assert observed["metrics"]["validation_gap"] == pytest.approx(.3)
    assert health.lr_factor == 1.
    state = json.loads(json.dumps(health.state_dict(), allow_nan=False))
    resumed = _linear(config, protocol=PROTOCOL, state=state, step=1)
    for monitor in (health, resumed):
        _commit(monitor, 2, 2.)
        assert monitor.validation(2, worse)["lr_recommendation"]["applied"]
        assert monitor.lr_factor == .5
        _commit(monitor, 3, 2.)
        monitor.validation(3, worse, final=True)
        assert monitor.state_dict()["bad_evaluations"] == 0
    assert resumed.state_dict() == health.state_dict()
    with pytest.raises(ValueError, match="monitor_state"):
        _linear(config, protocol=PROTOCOL, state=dict(state, lr_factor=.3), step=1)
    with pytest.raises(ValueError, match="monitor_state"):
        _linear(config, protocol=PROTOCOL, state=state, step=2)


def test_no_gap_without_bound_protocol_and_advice_does_not_modify_lr():
    health = _linear(dict(plateau_patience=1))
    health.validation(0, {"bpb": 1.})
    _commit(health, 1, 1.)
    report = health.validation(1, dict(bpb=1.1, target_ce=1.2))
    assert "validation_gap" not in report["metrics"]
    assert not report["lr_recommendation"]["applied"]
    assert health.lr_factor == 1.
    assert "profile_data_loading" in training_advice(dict(step_seconds=1., fetch_seconds=.5))


def test_explicit_stop_only_after_configured_streak():
    health = _linear(dict(monitor_interval=1, consecutive=2,
                          limits={"loss": dict(max=1., level="ERROR", action="stop")}))
    assert not _commit(health, 1, 2.)["alerts"]
    result = _commit(health, 2, 3.)
    assert result["alerts"][0]["level"] == "ERROR"
    assert health.stop_requested
    with pytest.raises(ValueError):
        health.begin(3)


@pytest.mark.parametrize("settings", [
    {"monitor_interval": 0}, {"sample_layers": [0]}, {"window": True},
    {"diagnostic_mode": True}, {"sigma": math.inf}, {"limits": {"loss": {"max": math.nan}}},
    {"auto_lr": True}, {"auto_lr": 1}, {"limits": {"loss": {"action": "skip"}}},
])
def test_invalid_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        _linear(settings)


def test_preflight_without_model_limits_embedding_and_layer_probes():
    with pytest.raises(ValueError, match="sample_layers"):
        validate_monitor_config(dict(enabled=True, sample_layers=[2]), n_layer=2, vocab_size=64)
    with pytest.raises(ValueError, match="token group"):
        validate_monitor_config(dict(enabled=True, token_groups={"special": [64]}), n_layer=2, vocab_size=64)
    assert validate_monitor_config({}, n_layer=2, vocab_size=64) is None


def test_trend_below_configured_limit_cannot_trigger_threshold_stop():
    health = _linear(dict(monitor_interval=1, limits={"loss": dict(max=10., action="stop")}))
    for step in range(1, 8):
        _commit(health, step, float(step))
    assert not health.stop_requested


def test_checkpoint_guard_checks_all_tensors_and_uncommitted_attempts():
    healthy = torch.ones((1024, 1025)).T
    require_finite_state({"weight": healthy})
    healthy[-1, -1] = math.inf
    with pytest.raises(FloatingPointError, match="model/weight"):
        require_finite_state({"weight": healthy})
    with pytest.raises(FloatingPointError, match="optimizer"):
        require_finite_state({}, {"state": [{"exp_avg_sq": torch.tensor([math.nan])}]})
    with pytest.raises(FloatingPointError, match="Negative"):
        require_finite_state({}, {"state": [{"second_momentum_buffer": torch.tensor([-1.])}]})
    health = _linear({})
    health.begin(1)
    with pytest.raises(RuntimeError, match="committed"):
        health.checkpoint_guard()


def _bad_peer(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        health = _linear(dict(monitor_interval=1))
        _commit(health, 1, 1.)
        if rank:
            health.optimizer.state[health.model.weight]["bad"] = torch.tensor(math.nan)
        with pytest.raises(RuntimeError, match="rank 1"):
            health.checkpoint_guard()
    finally:
        dist.destroy_process_group()


def test_peer_checkpoint_guard_rejects_partial_corruption(tmp_path):
    torch.multiprocessing.spawn(_bad_peer, args=((tmp_path / "group").as_uri(),), nprocs=2)
