"""Low-precision updates, compiled token collisions and group reward symmetry."""
from copy import deepcopy

import pytest
import torch

from nanochat.optim import MuonAdamW
from nanochat.training_routes.advantages import group_advantages
from test_base_four_step_resume import _exact
from test_optimizer_state_regressions import _adam


@pytest.mark.parametrize("dtype,policy", [(torch.bfloat16, "param"), (torch.bfloat16, "float32"),
                                           (torch.float16, "float32")])
def test_small_adam_updates_and_restart(dtype, policy):
    def make(value):
        p = torch.nn.Parameter(value.clone())
        p.grad = torch.ones_like(p)
        return p, MuonAdamW([dict(_adam(p), state_dtype=policy, lr=1e-4)])

    p, opt = make(torch.ones(8, 4, dtype=dtype))
    ref = torch.ones_like(p, dtype=torch.float32)
    for step in range(1, 101):
        opt.step()
        ref.sub_(1e-4)
        master = opt.state[p]["master_weight"]
        assert master.dtype == torch.float32 and bool((master < 1).all())
        assert torch.equal(p, master.to(dtype))
        if policy == "float32":
            _exact(master, ref)
        if step == 2:
            q, other = make(p.detach())
            saved = deepcopy(opt.state_dict())
            other.load_state_dict(saved, require_initialized=True)
            del saved["state"][0]["master_weight"]
            with pytest.raises(ValueError, match="master"):
                other.load_state_dict(saved, require_initialized=True)
        if step > 2:
            other.step()
            _exact(p, q)
            _exact(opt.state_dict(), other.state_dict())
    # BF16 moments introduce separate rounding. The visible value must
    # still land on the BF16 bin containing the FP32 reference.
    assert torch.equal(p, ref.to(dtype))


@pytest.mark.parametrize("method", ["grpo", "center", "rloo"])
@pytest.mark.parametrize("values", [[1., 1.-2**-24], [.1]*7, [2., 2.-2**-23], [.1, .7, 1.],
                                     [.1, .1, .1, .100001]])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA reward reduction"))])
def test_near_ties_preserve_advantage_signs(method, values, device):
    rewards = torch.tensor(values, dtype=torch.float32, device=device)
    d = rewards.double()
    ref = d - d.mean()
    if method == "grpo":
        ref /= d.std(unbiased=False).clamp_min(1e-6)
    elif method == "rloo":
        ref *= len(values) / (len(values) - 1)
    actual = group_advantages(rewards, method)
    assert torch.equal(actual.sign(), ref.sign())
    torch.testing.assert_close(actual, ref.float(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compiled embedding backward")
def test_compiled_repeated_token_gradient_bytes():
    from nanochat.gpt import GPT, GPTConfig

    model = GPT(GPTConfig(n_layer=1, n_embd=64, n_head=1, n_kv_head=1, vocab_size=320,
                          compute_dtype="float16", sequence_len=8)).cuda()
    model.init_weights()
    emb = model.transformer.wte
    compiled = torch.compile(lambda idx: emb(idx).half(), fullgraph=True, dynamic=False)
    gen = torch.Generator(device="cuda").manual_seed(82)
    grad = (torch.randn(1, 8, 64, generator=gen, device="cuda")
            * torch.logspace(-4, 4, steps=8, device="cuda")[None, :, None]).half()
    for tokens in ([17]*8, [256, 101, 56, 256, 101, 49, 49, 256], list(range(8))):
        idx = torch.tensor([tokens], device="cuda")
        expected = torch.autograd.grad(emb(idx).half(), emb.weight, grad)[0]
        for _ in range(200):
            _exact(torch.autograd.grad(compiled(idx), emb.weight, grad)[0], expected)
