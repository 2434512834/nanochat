import pytest
import torch

from nanochat.update_diagnostics import (
    capture_learned_gate_updates, capture_update_probe, probe_residual_gates, summarize_update_probe,
)


def test_update_probe_reports_sampled_ratio_and_nonfinite_parameter():
    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    optimizer = torch.optim.SGD([{"params": [parameter], "kind": "test"}], lr=1.0)
    probe = capture_update_probe(optimizer)
    with torch.no_grad():
        parameter.add_(torch.tensor([0.0, 1.0]))
    result = summarize_update_probe(probe)
    assert result["all_finite"]
    assert result["groups"][0]["update_ratio"] == pytest.approx(0.2)
    assert result["groups"][0]["parameter_norm"] == 5
    assert result["groups"][0]["update_norm"] == 1
    with torch.no_grad():
        parameter[0] = float("nan")
    result = summarize_update_probe(probe)
    assert not result["all_finite"]
    assert result["groups"][0]["update_ratio"] is None


def test_noncontiguous_parameter_is_reread_after_update():
    parameter = torch.nn.Parameter(torch.arange(1.0, 13.0).reshape(3, 4).t())
    assert not parameter.is_contiguous()
    optimizer = torch.optim.SGD([{"params": [parameter], "kind": "test"}], lr=1.0)
    probe = capture_update_probe(optimizer, values_per_group=3)
    with torch.no_grad():
        parameter[0, 0] += 1.0
    result = summarize_update_probe(probe)
    assert result["all_finite"]
    assert result["groups"][0]["update_ratio"] > 0


def test_gate_probe_preserves_training_mode_and_reports_each_stream():
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.residual import StreamGate

    model = GPT(GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=8,
                          vocab_size=64, qsa_budget=4, text_profile="qwen4",
                          qwen_gated_streams=True, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for module in model.modules():
        if isinstance(module, StreamGate):
            torch.nn.init.zeros_(module.up.weight)
            if module.inject is not None:
                torch.nn.init.zeros_(module.inject.weight)
    inputs = torch.tensor([[1, 2, 3]])
    report = probe_residual_gates(model, inputs)
    assert model.training
    assert report["stream_readout.read"] == {"mean": [.5] * 4, "saturation": [0.] * 4}
    assert report["transformer.h.0.attn_stream.write"] == report["stream_readout.read"]


def _learned_model(width=32):
    from nanochat.gpt import GPT, GPTConfig

    model = GPT(GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=width, sequence_len=8,
                          vocab_size=64, residual_mode="learned", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model


def test_gain_percentiles_match_linear_quantiles():
    from nanochat.update_diagnostics import _gain_percentiles

    for count in (1, 10, 21, 128):
        gain = torch.linspace(2, 0, count)
        expected = torch.quantile(gain, torch.tensor([.05, .5, .95]))
        torch.testing.assert_close(torch.stack(_gain_percentiles(gain)), expected)


def test_learned_gain_distribution_and_cleanup():
    model = _learned_model()
    first, second = (block.mixer for block in model.transformer.h)
    with torch.no_grad():
        model.transformer.wte.weight.fill_(1)
        first.gate[:16].fill_(-10)
        first.gate[16:].fill_(10)
        second.gate.zero_()
    inputs = torch.arange(8).unsqueeze(0)
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2]])
    rng = torch.get_rng_state()
    report = probe_residual_gates(model, inputs, document_ids=docs, reset_document_positions=True)
    assert torch.equal(torch.get_rng_state(), rng)
    assert report["transformer.h.0.mixer.gate"] == dict(
        gain_mean=1., gain_p05=0., gain_p50=1., gain_p95=2.,
        saturation_low=.5, saturation_high=.5, block_delta_to_input_norm=0.,
    )
    assert report["transformer.h.1.mixer.gate"] == dict(
        gain_mean=1., gain_p05=1., gain_p50=1., gain_p95=1.,
        saturation_low=0., saturation_high=0., block_delta_to_input_norm=0.,
    )
    with pytest.raises(ValueError, match="at least one token"):
        probe_residual_gates(model, inputs[:, :0])
    with pytest.raises(ValueError, match="threshold"):
        probe_residual_gates(model, inputs, threshold=.5)
    assert model.training and not first._forward_hooks and not second._forward_hooks


def test_learned_gate_probe_bounds_samples_and_checks_finiteness():
    model = _learned_model(width=128).eval()
    inputs = torch.tensor([[1]])
    with torch.no_grad():
        for block in model.transformer.h:
            gate = block.mixer.gate
            gate.fill_(3)
            gate.grad = torch.full_like(gate, 1e35)
        captured = capture_learned_gate_updates(model)
        gate.add_(4)
        gate.grad.zero_()
    report = probe_residual_gates(model, inputs, learned_updates=captured)
    assert not model.training
    assert report["transformer.h.0.mixer.gate"]["sampled_update_norm"] == 0
    stats = report["transformer.h.1.mixer.gate"]
    assert stats["sampled_values"] == 4096
    assert stats["local_preclip_grad_norm"] == pytest.approx(128 * 1e35)
    assert stats["sampled_update_norm"] == 64 * 4
    assert stats["sampled_update_ratio"] == pytest.approx(4 / 3)
    with torch.no_grad():
        gate[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        probe_residual_gates(model, inputs, learned_updates=captured)


def test_base_learned_probe_reports_real_updates_without_changing_resume(tmp_path, monkeypatch):
    import test_base_four_step_resume as trajectory
    import test_base_signal_resume as base

    full, resumed, args = trajectory._prepare(tmp_path, monkeypatch, trajectory._OBSERVE)
    args.extend(["--residual-mode=learned", "--ffn-activation=swiglu", "--reset-document-positions"])
    probe = ["--residual-gate-probe-every=2", "--residual-gate-probe-tokens=5"]
    for root, extra in ((full, []), (resumed, probe), (resumed, [*probe, "--resume-from-step=2"])):
        with monkeypatch.context() as env:
            if root == resumed and extra == probe:
                env.setenv("EXIT_AT_TWO", "1")
            result = base._run_training([*args, *extra], base_dir=root, send_signal=False)
        assert result.returncode == 0, result.stdout[-1200:] + result.stderr[-1800:]

    def checkpoint(root, step):
        return base.load_checkpoint_with_tokenizer(
            root / "base_checkpoints" / "trajectory", step, torch.device("cpu"), load_optimizer=True,
        )

    gate = "transformer.h.0.mixer.gate"
    for step in (2, 4):
        reference = checkpoint(full, step)
        weights, optimizer, meta, _ = checkpoint(resumed, step)
        trajectory._exact(reference[:2], (weights, optimizer))
        base._assert_trajectory_state(meta, reference[2])
        identity = meta["run_identity"]
        records = resumed / "base_checkpoints" / "trajectory" / "run_records"
        events = base._events(records / identity["run_id"] / identity["attempt_id"])
        updates = [e for e in events if e["event"] == "update" and "residual_gate_probe" in e]
        assert [e["step"] for e in updates] == [step]
        stats = updates[0]["residual_gate_probe"][gate]
        before = checkpoint(resumed, step - 1)[0][gate].double()
        expected = (weights[gate].double() - before).norm().item()
        assert stats["sampled_values"] == before.numel()
        assert stats["block_delta_to_input_norm"] > 0
        assert stats["local_preclip_grad_norm"] > 0
        assert stats["sampled_update_norm"] == pytest.approx(expected) and expected > 0
