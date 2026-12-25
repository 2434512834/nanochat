"""Exercise real copy targets, including the first sparse query, without training to a score."""
import pytest
import torch

from experiments.facts_ablation import LENGTHS, batch, corpus, encoded
from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.gpt import GPT, GPTConfig
from scripts.dsa_copy_probe import training_batches
from test_checkpoint_manager import make_tokenizer


def test_copy_curriculum_keeps_interpolation_and_extrapolation_held_out():
    tok = make_tokenizer()
    dev = None
    assert min(LENGTHS) < 8 < max(LENGTHS) < 13
    for seed in (42, 43, 44):
        _, pools, cases = corpus(tok, seed)
        if dev is not None:
            assert dev == cases
        dev = cases
        assert set(pools) == set(LENGTHS) and 8 not in pools
        seen = set()
        for n, examples in pools.items():
            assert all(len(text) == n for text in examples)
            assert not seen.intersection(examples) and len(set(examples)) == len(examples)
            seen.update(examples)
        for task, length in (("copy4", 4), ("copy8", 8), ("zh8", 8), ("copy13", 13), ("sparse8", 8)):
            answers = [a for t, _, _, a in cases if t == task]
            assert answers and not seen.intersection(answers)
            assert all(len(a) == length for a in answers)


def test_mixed_copy_sft_masks_prompt_and_padding_but_keeps_first_token_and_eos():
    tok = make_tokenizer()
    records = [("复制  AB12 ", "AB12"), ("复制春风秋雨", "春风秋雨"), ("复制123456789", "123456789")]
    pairs = [encoded(tok, q, a) for q, a in records]
    x, y = batch(pairs)
    pools = [(torch.tensor([prompt+gold]), len(prompt)) for prompt, gold in pairs]
    [(probe_x, probe_y)] = training_batches(pools, varied=True)
    assert torch.equal(x, probe_x) and torch.equal(y, probe_y)
    for i, ((prompt, gold), (question, answer)) in enumerate(zip(pairs, records, strict=True)):
        assert prompt == tok.render_for_completion({"messages": [
            {"role": "user", "content": question}, {"role": "assistant", "content": answer}]})
        assert gold == tok.encode(answer) + [tok.encode_special("<|assistant_end|>")]
        start = len(prompt)-1
        assert torch.all(y[i, :start] == -1)
        assert y[i, start:start+len(gold)].tolist() == gold
        assert torch.all(y[i, start+len(gold):] == -1)
        assert x[i, :start+len(gold)].tolist() == prompt + gold[:-1]


def test_visible_score_gap_boundary_controls_all_selector_gradients():
    # One head of dimension 16 makes the score scale exactly 1/4.
    layer = DeepSeekSparseAttention(GPTConfig(n_head=1, n_kv_head=1, n_embd=16,
                                              dsa_top_k=128, dsa_score_gap=4.), 0)
    assert layer.dsa_backward == "visible"
    # First row keeps all keys (gap exactly 4). The second prunes even below
    # top-k. The last row has 129 tied keys and must drop one.
    iq = torch.ones(3, 1, 1, 16, requires_grad=True)
    ik = torch.ones(3, 129, 16)
    ik[0, 0] = 2
    ik[1, 0] = 2.25
    ik.requires_grad_()
    weights = torch.ones(3, 1, 1, requires_grad=True)
    visible = torch.arange(129)[None, None, :] < torch.tensor([128, 32, 129])[:, None, None]
    ids, scores = layer._select(iq, ik, weights, visible)
    kept = scores.isfinite()
    assert kept.sum(-1).flatten().tolist() == [128, 1, 128]
    assert ids[2, 0].tolist() == list(range(128))
    scores[kept].sum().backward()
    for tensor in (iq, ik, weights):
        grad = tensor.grad
        assert torch.isfinite(grad).all() and not grad[0].count_nonzero()
        assert grad[1].count_nonzero() and grad[2].count_nonzero()
    assert not ik.grad[1, 1:].count_nonzero() and not ik.grad[2, 128:].count_nonzero()


@pytest.mark.parametrize("selection", ["complete", "score_gap", "top_k"])
def test_visible_copy_step_updates_index_only_if_keys_removed(selection, monkeypatch):
    tok = make_tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        cfg = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=64, window_pattern="L",
                        compute_dtype="float32", embedding_precision="C", sequence_len=256,
                        vocab_size=tok.get_vocab_size(), dsa_top_k=128, dsa_score_gap=4.)
        model = GPT(cfg)
        model.init_weights()
        model.configure_attention_backend("cpu", "sdpa")
        attn = model.transformer.h[0].attn
        attn.full_sequence_backend = "torch"
        # Exercise backward even on the first step, when c_proj may be zero.
        torch.nn.init.normal_(attn.c_proj.weight, std=.05)
        # A short prompt can still be pruned by score_gap. Compress the
        # score range in the two controls and inspect the real surviving keys.
        if selection != "score_gap":
            with torch.no_grad():
                attn.index_weight.weight.mul_(.01)
        select, counts = attn._select, []

        def observe(iq, ik, weights, visible):
            ids, scores = select(iq, ik, weights, visible)
            counts.append((visible.sum(-1), scores.isfinite().sum(-1)))
            return ids, scores

        monkeypatch.setattr(attn, "_select", observe)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        prefix = "背景。"*16 if selection == "top_k" else ""
        x, y = batch([encoded(tok, prefix+"复制"+s, s) for s in ("AB1234XY", "YX4321BA")])
        assert (x.size(1) > 128) == (selection == "top_k")
        before = attn.index_q.weight.detach().clone()
        head = model.lm_head.weight.detach().clone()
        loss = model(x, y)
        assert torch.isfinite(loss)
        [(visible, kept)] = counts
        sparse = selection != "complete"
        assert bool(((kept < visible) & (y != -1)).any()) == sparse
        if selection != "score_gap":
            assert torch.equal(kept, visible.clamp_max(128).expand_as(kept))
        loss.backward()
        grad = attn.index_q.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert bool(grad.count_nonzero()) == sparse
        opt.step()
        assert not torch.equal(head, model.lm_head.weight)
        assert (not torch.equal(before, attn.index_q.weight)) == sparse
        assert bool(opt.state[attn.index_q.weight]["exp_avg_sq"].count_nonzero()) == sparse
