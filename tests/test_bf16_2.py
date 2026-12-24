import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanochat.attention_common import rms_norm_fp32
from nanochat.common import resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.optim import MuonAdamW, adamw_step_bf16


class BF16UpdatesOnly(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        from torch.utils._pytree import tree_leaves
        result = func(*args, **(kwargs or {}))
        for value in tree_leaves((args, kwargs, result)):
            if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != torch.bfloat16:
                raise AssertionError(f"{func} used {value.dtype} inside the BF16 optimizer")
        return result


def configuration(mode, **extras):
    return GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_head=2,
                     n_kv_head=1, n_embd=64, compute_dtype=mode,
                     ffn_activation="swiglu", smear=True, **extras)


def make_model(mode, device):
    torch.manual_seed(42)
    with torch.device("meta"):
        model = GPT(configuration(mode))
    model.to_empty(device=device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    return model


class BF16TwoTests(unittest.TestCase):
    def test_policy_and_config_binding(self):
        with patch("torch.cuda.is_available", return_value=True), patch(
                "torch.cuda.get_device_capability", return_value=(8, 6)):
            policy = resolve_precision_policy("cuda:0", "bf16-2")
        self.assertEqual(policy.dtype, torch.bfloat16)
        self.assertEqual(policy.as_dict()["compute_dtype"], "bf16-2")
        self.assertEqual(policy.as_dict()["optimizer_arithmetic"], "bfloat16")
        cfg = parse_model_config(bind_model_config(configuration("bf16-2")), require_digest=True)
        self.assertEqual(cfg.compute_dtype, "bf16-2")
        with self.assertRaisesRegex(ValueError, "embedding_precision"):
            GPT(configuration("bf16-2", embedding_precision="C"))
        mla = configuration("bf16-2", use_mla=True)
        mla.n_kv_head = mla.n_head
        with self.assertRaisesRegex(ValueError, "native dense"):
            GPT(mla)

    def test_fp32_rmsnorm_output_matches_reference(self):
        x = torch.tensor([[0, 2e-5, -1e-4, 5e-3], [0.2, 3, -1, 0]],
                         dtype=torch.bfloat16, requires_grad=True)
        y = rms_norm_fp32(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(y, F.rms_norm(x.float(), (4,)).bfloat16()))
        y.float().sum().backward()
        self.assertEqual(x.grad.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_small_decay_is_rounded_away_in_bf16_update(self):
        weight = torch.ones(1, dtype=torch.bfloat16)
        scalar = weight.new_tensor
        grad = torch.zeros_like(weight)
        with BF16UpdatesOnly():
            adamw_step_bf16(weight, grad, grad.clone(), grad.clone(), torch.tensor(1),
                            scalar(.0002), scalar(.8), scalar(.995), scalar(1e-10), scalar(.01))
        self.assertEqual(weight.item(), 1)
        self.assertLess((torch.ones(1) * (1 - .0002 * .01)).item(), 1)

    def test_betas_that_only_round_to_one_in_bf16_are_rejected(self):
        group = {"kind": "adamw", "betas": (.8, .999), "eps": 1e-10}
        MuonAdamW._validate_update_scalars(group)
        with self.assertRaisesRegex(ValueError, "betas.*BF16"):
            MuonAdamW._validate_update_scalars({**group, "bf16_arithmetic": True})

    def test_bf16_gradient_norm_can_round_below_clip_threshold(self):
        outcomes = []
        for bf16_arithmetic in (False, True):
            p = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
            p.grad = torch.tensor([1, .05], dtype=torch.bfloat16)
            optimizer = MuonAdamW([{"kind": "adamw", "params": [p]}], bf16_arithmetic=bf16_arithmetic)
            optimizer.set_gradient_policy(1.0005)
            info = [{"param_infos": {p: {"grad_slice": p.grad, "is_small": True}}}]
            outcomes.append(optimizer._check_and_clip_reduced_gradients(info, rank=0, world_size=1))
        self.assertTrue(outcomes[0]["clipped"])
        self.assertFalse(outcomes[1]["clipped"])
        self.assertEqual(outcomes[1]["global_grad_norm"], 1.0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16")
    def test_training_storage_projection_gradients_and_state_reload(self):
        device = torch.device("cuda")
        x = torch.arange(32, device=device).reshape(2, 16) % 64
        y = (x + 1) % 64
        for mode in ("bfloat16", "bf16-2"):
            with self.subTest(mode=mode):
                model = make_model(mode, device)
                expected = torch.bfloat16 if mode == "bf16-2" else torch.float32
                self.assertEqual(model.transformer.wte.weight.dtype, torch.bfloat16)
                self.assertEqual(model.cos.dtype, torch.bfloat16)
                self.assertEqual(model.sin.dtype, torch.bfloat16)
                self.assertEqual(model.normalize is rms_norm_fp32, mode == "bf16-2")
                self.assertTrue(all((block.normalize is rms_norm_fp32) == (mode == "bf16-2")
                                    and block.attn.fp32_rms_norm == (mode == "bf16-2")
                                    for block in model.transformer.h))
                optimizer = model.setup_optimizer()
                selected = dict(model.named_parameters())
                names = ("smear_lambda", "smear_gate.weight", "resid_lambdas", "x0_lambdas", "backout_lambda",
                         "transformer.h.0.attn.c_q.weight", "transformer.h.0.attn.c_k.weight",
                         "transformer.h.0.attn.c_v.weight", "transformer.h.0.attn.c_proj.weight",
                         "transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_proj.weight",
                         "transformer.h.0.mlp.c_gate.weight", "lm_head.weight")
                before = {name: selected[name].detach().clone() for name in names}
                gates = []
                handle = model.smear_gate.register_forward_hook(
                    lambda module, args, value: gates.append(value.detach().sigmoid()))
                projection_dtypes = {}
                handles = []
                for name in names:
                    if name.endswith(".weight"):
                        module_name = name.removesuffix(".weight")

                        def collect_dtype(module, args, value, key=module_name):
                            projection_dtypes.setdefault(key, set()).add(value.dtype)

                        handles.append(model.get_submodule(module_name).register_forward_hook(
                            collect_dtype))
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(x, y)
                    self.assertEqual(loss.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    with BF16UpdatesOnly() if mode == "bf16-2" else nullcontext():
                        optimizer.step()
                handle.remove()
                for probe in handles:
                    probe.remove()
                self.assertEqual(len(projection_dtypes), len(handles))
                self.assertTrue(all(dtypes == {torch.bfloat16} for dtypes in projection_dtypes.values()))
                self.assertTrue(gates and all(value.dtype == torch.bfloat16 and
                                bool(((value >= 0) & (value <= 1)).all()) for value in gates))
                for name in names:
                    p = selected[name]
                    self.assertEqual(p.dtype, expected, name)
                    self.assertEqual(p.grad.dtype, expected, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    self.assertTrue(torch.count_nonzero(p.grad), name)
                    self.assertTrue(torch.count_nonzero(p != before[name]), name)
                copy = make_model(mode, device)
                copy.load_state_dict(model.state_dict(), assign=True)
                copy.configure_parameter_storage(require_match=True)
                restored = copy.setup_optimizer()
                restored.load_state_dict(optimizer.state_dict())
                if mode == "bf16-2":
                    state = optimizer.state_dict()
                    for group in state["param_groups"]:
                        group.pop("bf16_arithmetic")
                    with self.assertRaisesRegex(ValueError, "arithmetic differs"):
                        restored.load_state_dict(state)
                self.assertTrue(torch.equal(model(x, y), copy(x, y)))
                for current, resumed in zip(optimizer.state.values(), restored.state.values()):
                    self.assertEqual(set(current), set(resumed))
                    for key, value in current.items():
                        if isinstance(value, torch.Tensor):
                            self.assertEqual(value.dtype, resumed[key].dtype)
                            self.assertTrue(torch.equal(value, resumed[key]))
                        else:
                            self.assertEqual(value, resumed[key])


if __name__ == "__main__":
    unittest.main()
