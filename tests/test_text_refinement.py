"""Regressions for the optional token-local FFN and depth initialization."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.engine import KVCache
from experiments.text_lab.experiments.refinement import RefinedGPT

CFG = GPTConfig(n_layer=3, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64,
                sequence_len=16, compute_dtype="float32", ffn_activation="swiglu", ffn_hidden_dim=80)
X = torch.tensor([[1, 2, 4, 8, 16, 10], [3, 8, 7, 12, 14, 5]])


def build(**changes):
    extra = {k: changes.pop(k) for k in list(changes) if k.startswith("ffn_refine_")}
    cfg = replace(CFG, **changes)
    with torch.device("meta"):
        m = RefinedGPT(cfg, **extra) if extra else GPT(cfg)
    m.to_empty(device="cpu")
    torch.manual_seed(714)
    m.init_weights()
    m.configure_attention_backend("cpu", "sdpa")
    return m


class TextRefinement(unittest.TestCase):
    def test_old_config_identity_and_roundtrip(self):
        legacy = GPTConfig(ffn_activation="relu2", ffn_hidden_dim=None,
                           attention_layout="auto", attention_last_readout="auto")
        legacy_document = bind_model_config(legacy, schema_version=1)
        self.assertEqual(legacy_document["model_config_sha256"],
                         "4684d7afc57a17d75027c8c8fbb0912b10e53dd71218529750305fe958b87f8b")
        self.assertEqual(parse_model_config(legacy_document, require_digest=True), legacy)
        cfg = replace(CFG, depth_init="scaled")
        doc = bind_model_config(cfg)
        self.assertEqual(parse_model_config(doc, require_digest=True), cfg)
        doc["model_config"].update(ffn_refine_dim=0, ffn_refine_steps=1, ffn_refine_activation="silu")
        with self.assertRaisesRegex(ValueError, "unknown GPTConfig fields"):
            parse_model_config(doc, require_digest=True)
        for key, value in (("ffn_refine_steps", 3), ("ffn_refine_dim", 16),
                           ("ffn_refine_activation", "identity"), ("ffn_refine_dim", False)):
            bad = deepcopy(doc)
            bad["model_config"][key] = value
            with self.assertRaisesRegex(ValueError, "unknown GPTConfig fields"):
                parse_model_config(bad, require_digest=True)
        doc = bind_model_config(cfg)
        doc["model_config"]["depth_init"] = "legacy"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            parse_model_config(doc, require_digest=True)

    def test_no_production_refinement(self):
        from scripts.training_cli import base_parser
        model = build()
        self.assertFalse(any(hasattr(b, "refine") for b in model.transformer.h))
        self.assertFalse(any(".refine." in k for k in model.state_dict()))
        with self.assertRaises(SystemExit):
            base_parser().parse_args(["--ffn-refine-dim=16"])

    def test_invalid(self):
        for opts in (dict(ffn_refine_dim=True), dict(ffn_refine_dim=-2), dict(ffn_refine_dim=0, ffn_refine_steps=2),
                     dict(ffn_refine_dim=16, ffn_refine_steps=False), dict(ffn_refine_dim=0, ffn_refine_activation="identity"),
                     dict(ffn_refine_dim=16, experts=3), dict(ffn_refine_dim=16, mx_qat=True),
                     dict(depth_init="oops"),dict(ffn_refine_dim=16,ffn_refine_activation="relu6")):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                build(**opts)

    def test_count_and_cold_start(self):
        base = build()
        extra = CFG.n_layer * CFG.n_embd ** 2
        for opts, k in ((dict(residual_mode="learned"), 1), (dict(ffn_refine_dim=16), 1),
                        (dict(ffn_refine_dim=16, ffn_refine_steps=4), 4)):
            m = build(**opts)
            self.assertEqual(m.num_scaling_params()["total"] - base.num_scaling_params()["total"], extra)
            self.assertEqual(m.num_matmul_params() - base.num_matmul_params(), k * extra)
            self.assertEqual(m.estimate_flops() - base.estimate_flops(), 6 * k * extra)
            self.assertEqual(m.estimate_decode_flops(4) - base.estimate_decode_flops(4), 2 * k * extra)
            self.assertEqual(m.estimate_prefill_flops(4) - base.estimate_prefill_flops(4), 8 * k * extra)
            if "ffn_refine_dim" in opts:
                torch.testing.assert_close(base(X), m(X), rtol=0, atol=0)

    def test_update_resume_and_kv(self):
        opts = dict(ffn_refine_dim=16, ffn_refine_steps=2)
        m = build(**opts)
        opt = m.setup_optimizer()
        def run(model, optimizer):
            losses = []
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                loss = model(X, X.roll(-1, 1))
                loss.backward()
                for b in model.transformer.h:
                    for p in b.refine.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
                optimizer.step()
                losses.append(loss.detach().item())
            return losses
        run(m, opt)
        for b in m.transformer.h:
            self.assertGreater(b.refine.down.weight.grad.abs().max().item(), 0)
            self.assertGreater(b.refine.up.weight.abs().max().item(), 0)
        snapshot = deepcopy((m.state_dict(), opt.state_dict()))
        left = run(m, opt)
        restored = build(**opts)
        restored.load_state_dict(snapshot[0],strict=True)
        opt2 = restored.setup_optimizer()
        opt2.load_state_dict(snapshot[1])
        self.assertEqual(left, run(restored, opt2))
        torch.testing.assert_close(m.state_dict(), restored.state_dict(), rtol=0, atol=0)
        self.assertEqual(opt.state_dict()["param_groups"], opt2.state_dict()["param_groups"])
        torch.testing.assert_close(opt.state_dict()["state"], opt2.state_dict()["state"], rtol=0, atol=0)
        with torch.inference_mode():
            m.eval()
            cache = KVCache(2,2,16,8,3,"cpu",torch.float32)
            pred = torch.cat([m(chunk,kv_cache=cache) for chunk in X.split([2,3,1], dim=1)],dim=1)
            torch.testing.assert_close(pred, m(X), rtol=2e-4, atol=2e-5)
            self.assertTrue((cache.cache_seqlens == 6).all())
            alt=X.clone()
            alt[:,3:] += 1
            torch.testing.assert_close(m(X)[:,:3],m(alt)[:,:3],atol=1e-6,rtol=1e-5)
            doc=torch.tensor([[0,0,0,1,1,1]]*2)
            packed=m(X,document_ids=doc)
            torch.testing.assert_close(packed[:,3:],m(X[:,3:]),atol=2e-5,rtol=2e-4)

    def test_depth_init(self):
        old = build(n_layer=12)
        new = build(n_layer=12,depth_init="scaled")
        torch.testing.assert_close(new.resid_lambdas, 1 + (old.resid_lambdas-1)/2)
        torch.testing.assert_close(new.x0_lambdas, old.x0_lambdas/2)
        ident = build(depth_init="identity")
        torch.testing.assert_close(ident.resid_lambdas,torch.ones(3))
        torch.testing.assert_close(ident.x0_lambdas,torch.zeros(3))
        self.assertEqual(ident.backout_lambda.item(),torch.tensor([.2]).item())

    def test_activation_control_and_bfloat16(self):
        for activation in ("silu","identity"):
            m = build(ffn_refine_dim=16, ffn_refine_activation=activation, compute_dtype="bfloat16")
            m(X, X.roll(-1,1)).backward()
            for block in m.transformer.h:
                self.assertTrue(torch.isfinite(block.refine.up.weight.grad).all())
                self.assertTrue(block.refine.up.weight.grad.abs().max().item() > 0)


if __name__ == "__main__":
    unittest.main()
