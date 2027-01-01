import copy
import json

import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import MuonAdamW, NonFiniteGradientError


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_last_parameter_prevents_all_updates(device, bad):
    params = [torch.nn.Parameter(torch.ones(8, 8, device=device)) for _ in range(5)]
    for param in params:
        param.grad = torch.ones_like(param)
    params[-1].grad[0, 0] = bad
    optimizer = MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95,
                               ns_steps=5, beta2=.9, weight_decay=.1)])
    with pytest.raises(NonFiniteGradientError):
        optimizer.step()
    assert not optimizer.state and all(torch.all(param == 1) for param in params)


@pytest.mark.parametrize("device,dtype", [
    ("cpu", "float32"),
    pytest.param("cuda", "float32", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="needs CUDA")),
    pytest.param("cuda", "bfloat16", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="needs CUDA BF16")),
])
def test_muon_adamw_update_and_reload(device, dtype):
    torch.manual_seed(42)
    model = GPT(GPTConfig(n_layer=3, n_embd=64, n_head=4, n_kv_head=4, sequence_len=32,
                          dsa_top_k=8, ffn_activation="swiglu", vocab_size=128,
                          smear=True, backout=True, residual_lambda=True,
                          compute_dtype=dtype)).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    models = [model, copy.deepcopy(model)]
    optimizers = [m.setup_optimizer() for m in models]
    for step in range(3):
        x = torch.randint(128, (2, 32), device=device)
        y = x.roll(-1, 1)
        y[:, 15] = -1
        docs = torch.arange(32, device=device).expand_as(x) // 16
        runs = []
        for current, optimizer in zip(models, optimizers, strict=True):
            optimizer.set_gradient_policy(.1)
            optimizer.zero_grad(set_to_none=True)
            logits = current(x, document_ids=docs)
            losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="none")
            (losses.sum() / y.ne(-1).sum()).backward()
            grads = [param.grad.clone() for param in current.parameters()]
            before = [param.detach().clone() for param in current.parameters()]
            optimizer.step()

            # AdamW clips its original gradients. Muon clips its private stack.
            muon = {id(param) for group in optimizer.param_groups if group["kind"] == "muon"
                    for param in group["params"]}
            for grad, param in zip(grads, current.parameters(), strict=True):
                expected = grad if id(param) in muon else grad * optimizer.last_step_stats["clip_coefficient"]
                assert torch.equal(expected, param.grad)

            deltas = [param.detach() - old for param, old in zip(current.parameters(), before, strict=True)]
            assert any(torch.count_nonzero(delta) for delta, param in
                       zip(deltas, current.parameters(), strict=True) if id(param) in muon)
            assert all(torch.isfinite(delta).all() for delta in deltas)
            state = copy.deepcopy(optimizer.state_dict())
            for group in state["param_groups"]:
                if group["kind"] == "muon":
                    moments = state["state"][group["params"][0]]
                    for key in ("momentum_buffer", "second_momentum_buffer"):
                        assert torch.isfinite(moments[key]).all()
            runs.append((logits.detach(), losses.detach(), grads, deltas, state))

        assert runs[0][-1].pop("param_groups") == runs[1][-1].pop("param_groups")
        for key, state in runs[0][-1]["state"].items():
            if "master_dtype" in state:
                assert state.pop("master_dtype") == runs[1][-1]["state"][key].pop("master_dtype")
        torch.testing.assert_close(*runs, rtol=1e-5, atol=1e-6)
        if step == 1:
            saved = copy.deepcopy(optimizers[1].state_dict())
            optimizers[1] = models[1].setup_optimizer()
            optimizers[1].load_state_dict(saved, require_initialized=True)


def test_update_report_includes_backout_and_rejects_broadcast(monkeypatch, capsys):
    from scripts import d32_numeric

    states = {i: {"backout_lambda": torch.tensor([0.25 * i]), "matrix": torch.eye(2) * i,
                  "counter": torch.tensor(i)} for i in (1, 2)}
    monkeypatch.setattr(d32_numeric, "weights", lambda root, step: states[step])
    d32_numeric.updates(None)
    report = json.loads(capsys.readouterr().out)
    assert report["non_matrix_update_l2"] == {"backout_lambda": 0.25}
    assert report["update_l2"]["matrix"] == pytest.approx(2 ** 0.5)
    states[2]["backout_lambda"] = torch.zeros(2)
    with pytest.raises(ValueError, match="backout_lambda"):
        d32_numeric.updates(None)
