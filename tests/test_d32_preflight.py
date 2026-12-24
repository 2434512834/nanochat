import copy

import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import MuonAdamW, NonFiniteGradientError


def make_optimizer(params):
    return MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95,
                           ns_steps=5, beta2=.9, weight_decay=.1)])


@pytest.mark.parametrize("chunk", [-1, 1, True, 1.5, None])
def test_invalid_chunk(chunk):
    p = torch.nn.Parameter(torch.ones(2, 2))
    p.grad = torch.ones_like(p)
    opt = make_optimizer([p])
    opt.muon_update_chunk = chunk
    with pytest.raises(ValueError, match="muon_update_chunk"):
        opt.step()
    assert not opt.state


def test_bad_last_chunk_prevents_all_updates():
    params = [torch.nn.Parameter(torch.ones(8, 8)) for _ in range(5)]
    for p in params:
        p.grad = torch.ones_like(p)
    params[-1].grad[0, 0] = torch.nan
    opt = make_optimizer(params)
    opt.muon_update_chunk = 2
    with pytest.raises(NonFiniteGradientError):
        opt.step()
    assert not opt.state and all(torch.all(p == 1) for p in params)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("matched", [False, True], ids=["trajectory", "matched"])
def test_chunked_fp32_update_and_reload(device, matched):
    torch.manual_seed(42)
    model = GPT(GPTConfig(n_layer=3, n_embd=64, n_head=4, n_kv_head=4, sequence_len=32,
                          dsa_top_k=8, ffn_activation="swiglu", vocab_size=128,
                          compute_dtype="float32")).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    models = [model, copy.deepcopy(model)]
    optimizers = [m.setup_optimizer() for m in models]
    for i in range(3):
        # Diagnose the per-update error separately from drift through the model.
        # Keep the independent trajectory as a separate strict acceptance gate.
        if matched:
            models[1].load_state_dict(models[0].state_dict())
            if i:
                optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()), require_initialized=True)
        x = torch.randint(128, (2, 32), device=device)
        y = x.roll(-1, 1)
        y[:, 15] = -1
        docs = torch.arange(32, device=device).expand_as(x) // 16
        runs = []
        for chunk, m, opt in zip((0, 2), models, optimizers):
            opt.muon_update_chunk = chunk
            opt.set_gradient_policy(.1)
            opt.zero_grad(set_to_none=True)
            logits = m(x, document_ids=docs)
            losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="none")
            (losses.sum()/y.ne(-1).sum()).backward()
            grads = [p.grad.clone() for p in m.parameters()]
            before = [p.detach().clone() for p in m.parameters()]
            opt.step()
            # AdamW operates on the original gradient and clips it in place.
            # Muon operates on a private stack, which must never alias p.grad.
            muon = {id(p) for group in opt.param_groups if group["kind"] == "muon"
                    for p in group["params"]}
            for grad, p in zip(grads, m.parameters()):
                expected = grad if id(p) in muon else grad * opt.last_step_stats["clip_coefficient"]
                assert torch.equal(expected, p.grad)
            runs.append((logits.detach(), losses.detach(), grads,
                         [p.detach()-old for p, old in zip(m.parameters(), before)],
                         opt.state_dict()))
        # Group metadata includes strings. Compare it exactly, and compare the
        # tensor-valued state and full forward/backward with the FP32 thresholds.
        assert runs[0][-1].pop("param_groups") == runs[1][-1].pop("param_groups")
        torch.testing.assert_close(*runs, rtol=1e-5, atol=1e-6)
        if i == 1:
            saved = copy.deepcopy(optimizers[1].state_dict())
            optimizers[1] = models[1].setup_optimizer()
            optimizers[1].load_state_dict(saved, require_initialized=True)
