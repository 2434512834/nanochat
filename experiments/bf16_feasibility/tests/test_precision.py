"""Numerical rounding checks and the real CUDA optimizer resume path."""

import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from ..arithmetic_optimizer import bf16_add
from ..experiment import checkpoint, restore
from ..optimizer import make_optimizer
from ..precision import build_model, storage
from ..stochastic_rounding import stochastic_round


CFG = json.loads((Path(__file__).parents[1] /
                  os.getenv("NANOCHAT_BF16_TEST_CONFIG", "config.yaml")).read_text())


def gen(seed, device="cpu"):
    return torch.Generator(device=device).manual_seed(seed)


class RoundingTest(unittest.TestCase):
    def test_bf16_add_preserves_residual_and_samples_both_signs(self):
        for sign in (-1, 1):
            a = torch.full((100_000,), sign, dtype=torch.bfloat16)
            b = torch.full_like(a, sign / 1024)
            rnd, _ = bf16_add(a, b, gen(42))
            self.assertTrue(((rnd == a) | (rnd == sign * (1 + 1 / 128))).all())
            self.assertLess(abs((rnd != a).float().mean().item() - 0.125), 0.006)
            self.assertTrue(torch.equal(rnd, bf16_add(a, b, gen(42))[0]))
    def test_exact_signed_zero_subnormal_and_limits(self):
        low = torch.finfo(torch.bfloat16).smallest_normal / 128
        high = torch.finfo(torch.bfloat16).max
        x = torch.tensor([0.0, -0.0, low, -low, high, -high], dtype=torch.float32)
        y = stochastic_round(x, gen(42))
        self.assertTrue(torch.equal(x.view(torch.int32), y.float().view(torch.int32)))
        samples = torch.tensor([low / 2, -low / 2, high - 2.0 ** 119, -high + 2.0 ** 119])
        rounded = stochastic_round(samples, gen(42)).float()
        self.assertTrue(torch.isfinite(rounded).all())
        self.assertTrue(all(r in (0, low) for r in rounded[:1]))
        self.assertTrue(all(r in (0, -low) for r in rounded[1:2]))
        for bad in [float("inf"), float("nan"), torch.finfo(torch.float32).max,
                    -torch.finfo(torch.float32).max]:
            with self.assertRaises(ValueError):
                stochastic_round(torch.tensor([bad]), gen(42))

    def test_unbiased_adjacent_and_reproducible(self):
        for sign in (1, -1):
            for fraction in (0.125, 0.5, 0.875):
                value = sign * (1 + fraction / 128)
                x = torch.full((200_000,), value)
                y = stochastic_round(x, gen(42)).float()
                self.assertTrue(torch.equal(y, stochastic_round(x, gen(42)).float()))
                self.assertTrue(torch.all((y == sign) | (y == sign * (1 + 1 / 128))))
                rate = (y.abs() != 1).float().mean().item()
                self.assertLess(abs(rate - fraction), 0.006)
                self.assertLess(abs(y.mean().item() - value), 0.006 / 128)

    def test_sub_ulp_updates_reach_persistent_storage(self):
        weight = torch.ones(100_000, dtype=torch.bfloat16)
        candidate = weight.float() + 1 / 1024
        self.assertTrue(torch.equal(weight, candidate.bfloat16()))
        weight.copy_(stochastic_round(candidate, gen(42)))
        self.assertLess(abs((weight != 1).float().mean().item() - 0.125), 0.008)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA integration")
class OptimizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # This experiment compares a fresh model across arms. Unrelated
        # projection shapes in the shared pytest process can exhaust the
        # static reduction specializations before the first arm even runs.
        from inspect import unwrap
        from nanochat import optim
        for fn in (optim._prepare_fp32, optim._scale_fp32):
            code = unwrap(fn).__code__
            torch._dynamo.reset_code(code)
            cls.addClassCleanup(torch._dynamo.reset_code, code)

    def test_native_a_and_pure_state(self):
        # Each BF16 arm enables TF32 process-wide, including under unittest.
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        self.addCleanup(setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
        for arm in CFG["arms"]:
            with self.subTest(arm=arm):
                self.check_arm(arm)

    def check_arm(self, arm):
        cfg = {**CFG, "layers": 2, "context": 32}
        device = torch.device("cuda")
        model = build_model(cfg, device, arm == "A")
        optimizer = make_optimizer(model, cfg, arm)
        if arm == "A":
            self.assertEqual(type(optimizer).__name__, "MuonAdamW")
            self.assertEqual(model.transformer.wte.weight.dtype, torch.bfloat16)
            self.assertEqual(model.lm_head.weight.dtype, torch.float32)
        self.assertEqual({g["kind"] for g in optimizer.param_groups}, {"adamw", "muon"})
        sampler = gen(123)
        identity = {"arm": arm}

        def one(m, o, g):
            o.zero_grad(set_to_none=True)
            x = torch.randint(cfg["vocab"], (2, 32), generator=g).cuda()
            y = torch.roll(x, -1, dims=1)
            loss = m(x, y)
            loss.backward()
            o.step()
            return loss.item()

        one(model, optimizer, sampler)
        if arm != "A" and CFG.get("optimizer_arithmetic") == "bf16":
            from torch.utils._python_dispatch import TorchDispatchMode
            from torch.utils._pytree import tree_leaves

            class AssertBF16(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    result = func(*args, **(kwargs or {}))
                    for value in tree_leaves((args, kwargs, result)):
                        if isinstance(value, torch.Tensor) and value.is_floating_point():
                            if value.dtype != torch.bfloat16:
                                raise AssertionError(f"{func} saw {value.dtype}")
                    return result

            with AssertBF16():
                optimizer.step()
        physical = storage(model, optimizer, arm != "A")
        if arm != "A":
            self.assertEqual(list(physical["weights"]), ["torch.bfloat16"])
            self.assertEqual(list(physical["gradients"]), ["torch.bfloat16"])
            self.assertEqual(list(physical["optimizer_state"]), ["torch.bfloat16"])
            self.assertFalse(any(isinstance(v, torch.Tensor) and v.dtype == torch.float32
                                 for v in vars(optimizer).values()))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.pt"
            checkpoint(path, model, optimizer, sampler, 1, [], identity)
            expected = one(model, optimizer, sampler)
            expected_rng = sampler.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
            model2 = build_model(cfg, device, arm == "A")
            optimizer2 = make_optimizer(model2, cfg, arm)
            sampler2 = gen(999)
            self.assertEqual(restore(path, model2, optimizer2, sampler2, identity)[0], 1)
            self.assertEqual(expected, one(model2, optimizer2, sampler2))
            actual_rng = sampler2.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
            self.assertTrue(all(torch.equal(left, right) for left, right in zip(expected_rng, actual_rng)))
            for key, wanted in model.state_dict().items():
                self.assertTrue(torch.equal(wanted, model2.state_dict()[key]))
            for p, q in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.equal(p, q))
            for state1, state2 in zip(optimizer.state.values(), optimizer2.state.values()):
                self.assertEqual(set(state1), set(state2))
                for name, value in state1.items():
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, state2[name]))
                    else:
                        self.assertEqual(value, state2[name])
            if arm != "A":
                self.assertTrue(torch.equal(optimizer.generator.get_state(), optimizer2.generator.get_state()))
