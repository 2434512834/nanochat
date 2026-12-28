"""A meta -> empty transfer must not choose experts from stale memory."""
import unittest
import torch
from nanochat.gpt import GPT, GPTConfig


class RoutingInit(unittest.TestCase):
    def test_fresh_and_loaded_bias(self):
        cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64,
                        sequence_len=16, compute_dtype="float32", text_profile="qwen4", attention_layout="grouped-qsa",
                        qsa_budget=8, ffn_activation="swiglu", experts=4,
                        expert_top_k=2, router_bias_rate=.01, first_dense_layers=1)
        with torch.device("meta"):
            m = GPT(cfg)
        m.to_empty(device="cpu")
        routed = [b.mlp for b in m.transformer.h if hasattr(b.mlp, "route_bias")]
        self.assertEqual(len(routed), 3)
        for block in routed:
            block.route_bias.fill_(float("nan"))
        m.init_weights()
        for block in routed:
            torch.testing.assert_close(block.route_bias, torch.zeros_like(block.route_bias))
            block.route_bias.copy_(torch.arange(4.))
        state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.init_weights()
        m.load_state_dict(state, strict=True)
        for block in routed:
            torch.testing.assert_close(block.route_bias, torch.arange(4.))


if __name__ == "__main__":
    unittest.main()
