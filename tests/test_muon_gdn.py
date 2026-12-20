import inspect

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import muon_step_fused, polar_express_coeffs_8
from scripts.generate_pe8 import schedule


def test_eight_step_coefficients():
    assert len(polar_express_coeffs_8) == 8
    for actual, expected in zip(polar_express_coeffs_8, schedule()):
        assert actual == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("steps", [5, 8])
@pytest.mark.parametrize("rows", [0, 8, 2])
def test_iteration_count_and_gram_shape(steps, rows):
    shapes = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.bmm.default:
                shapes.append(tuple(out.shape))
            return out

    grad = torch.randn(2, 24, 8)
    param = torch.zeros_like(grad)
    with Recorder():
        inspect.unwrap(muon_step_fused)(
            grad, param, torch.zeros_like(grad), torch.zeros(2, 24, 1),
            *map(torch.tensor, (0.95, 0.02, 0., 0.9)), steps, -1, False, rows,
        )
    assert len(shapes) == 3 * steps
    assert shapes[::3] == [(48 // (rows or 24), rows or 8, rows or 8)] * steps
    assert torch.isfinite(param).all() and param.norm() > 0


def test_only_gdn_qkv_is_split_and_resume_checks_layout():
    # FFN width deliberately collides with the QKV matrix shape.
    model = GPT(GPTConfig(n_layer=4, n_embd=128, n_head=2, n_kv_head=2,
                          sequence_len=128, vocab_size=256, qsa_budget=16,
                          ffn_hidden_dim=384, ffn_activation="swiglu"))
    head = model.setup_optimizer(gdn_qkv_split="head")
    proj = model.setup_optimizer(gdn_qkv_split="projection")
    for opt, rows in ((head, 64), (proj, 128)):
        affected = {p for group in opt.param_groups if group.get("block_rows") == rows
                    for p in group["params"]}
        assert affected == {b.attn.qkv.weight for b in model.transformer.h[:3]}
        opt.load_state_dict(opt.state_dict())
    with pytest.raises(ValueError, match="block_rows"):
        head.load_state_dict(proj.state_dict())
