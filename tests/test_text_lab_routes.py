from types import SimpleNamespace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.rollout import sample_group, specification
from test_checkpoint_manager import make_tokenizer


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gated_gqa_update_and_cache(device):
    from dataclasses import replace
    from nanochat.engine import KVCache
    from nanochat.model_config import bind_model_config, parse_model_config
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=2, sequence_len=16,
                    vocab_size=64, compute_dtype="float32", attention_output_gate=True)
    torch.manual_seed(137)
    with torch.device("meta"):
        model = GPT(cfg)
        base = GPT(replace(cfg, attention_output_gate=False))
    assert "attention_output_gate" not in bind_model_config(base.config)["model_config"]
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    assert model.num_matmul_params() - base.num_matmul_params() == 2 * 64**2
    with pytest.raises(ValueError, match="attention_output_gate"):
        GPT(replace(cfg, experts=4))
    model.to_empty(device=device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    ids = torch.randint(64, (2, 9), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        model(ids, ids.roll(-1, 1)).backward()
        opt.step()
    for block in model.transformer.h:
        w = block.attn.output_gate.weight
        assert w.grad.isfinite().all() and w.abs().max() > 0
    model.eval()
    with torch.inference_mode():
        cache = KVCache(2, 2, 16, 16, 2, device, torch.float32)
        got = torch.cat([model(chunk, kv_cache=cache) for chunk in ids.split([4, 4, 1], 1)], 1)
        torch.testing.assert_close(got, model(ids), atol=1e-5, rtol=2e-4)


def test_qwen4_router_bias_reinitialized_after_empty():
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=32,
                    vocab_size=32, compute_dtype="float32", experts=4, expert_top_k=2,
                    text_profile="qwen4", attention_layout="grouped-qsa", qsa_budget=8, qsa_index_dim=8, qsa_rope_dim=4,
                    ffn_activation="swiglu", router_bias_rate=.01)
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu")
    for block in m.transformer.h:
        block.mlp.route_bias.fill_(float("nan"))
    m.init_weights()
    for block in m.transformer.h:
        assert torch.equal(block.mlp.route_bias, torch.zeros(4))
        assert block.mlp.router.weight.isfinite().all()


@pytest.mark.parametrize("interactive", [True, False])
def test_last_action_exhausts_budget_without_masking_unsampled_turn(interactive):
    tok = make_tokenizer()
    prefix = tok.render_next_turn("finish")
    end = tok.encode_special("<|assistant_end|>")
    reply = tok.encode("left") + [end]
    gold = '["direct"]' if interactive else "ok"
    if interactive:
        env = dict(initial="home", goal="end", max_steps=3, interactive=True,
                   transitions={"home": {"direct": "end", "left": "other"}, "other": {"right": "end"}})
        spec = specification(dict(environment=env, prompt="finish"), "agent", gold)
    else:
        spec = ("exact", [dict(action="left", observation="other")], [], {}, 0.)
    ex = ((prefix + tok.encode(gold), [-100]*(len(prefix)-1) + tok.encode(gold) + [end]),)
    args = SimpleNamespace(reply_budget=32, episode_budget=len(reply))
    sample, = sample_group(SimpleNamespace(generate=lambda *a, **kw: reply),
                           tok, ex, None, 256, args, None, True, {tuple(prefix): spec}, audit=True)
    (ids, labels), raw, lengths, issue, _ = sample
    assert issue == "budget" and raw == 0
    assert len(ids) == len(labels)
    assert [t for t in labels if t != -100] == reply
    assert sum(lengths) == len(reply)
