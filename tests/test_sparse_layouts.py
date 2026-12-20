import pytest
import torch

from nanochat.attention.indexer_loss import IndexTeacher
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("layout", ["qsa", "dsa"])
def test_sparse_layout_train_and_decode(layout, device):
    torch.manual_seed(13)
    latent = layout == "dsa"
    options = (dict(dsa_top_k=3, dsa_mla=True, dsa_index_pattern="FFSS",
                    dsa_index_dim=12, dsa_index_heads=6) if latent else
               dict(qsa_budget=4, qsa_kv_heads=2, qsa_index_dim=4, qsa_rope_dim=4))
    kv_heads = 4 if latent else 2
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=kv_heads, n_embd=32, sequence_len=32,
                    vocab_size=64, compute_dtype="float32", **options)
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    model = GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.08)
    ids = torch.randint(64, (2, 19), device=device)
    model(ids, targets=ids).backward()
    selector = model.transformer.h[0 if latent else 3].attn
    assert selector.index_q.weight.grad.norm() > 0
    if latent:
        assert not hasattr(model.transformer.h[-1].attn, "index_q")
        teacher = IndexTeacher(selected_only=True)
        selector.observer = teacher
        model(ids)
        assert teacher.summary()["kl"] >= -1e-6
        selector.observer = None
    model.eval()
    with torch.no_grad():
        cache = KVCache(2, kv_heads, 32, 8, 4, device, torch.float32, latent=latent,
                        kv_layers=model.kv_cache_layers())
        chunks = [model(part, kv_cache=cache) for part in ids.split([1, 4, 7, 5, 2], 1)]
        torch.testing.assert_close(torch.cat(chunks, 1), model(ids), atol=2e-5, rtol=2e-4)
        if latent:
            assert set(cache.hybrid) == {0, 1}
            assert cache.hybrid[1][0].shape == (2, 19, 12)
        else:
            complete, tail, _, _ = cache.hybrid[3]
            assert complete.shape == (2, 4, 4) and tail.size(1) == 3


def test_selected_kl_excludes_other_keys():
    from nanochat.attention.dsa import DeepSeekSparseAttention
    from nanochat.attention.indexer_loss import _index_loss
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=32, dsa_top_k=2)
    layer = DeepSeekSparseAttention(cfg, 0)
    x = torch.randn(1, 1, 32)
    k = torch.randn(1, 5, 4, 8)
    target = torch.tensor([[[0.4, 0.25, 0.19, 0.1, 0.06]]])
    visible = torch.ones_like(target, dtype=torch.bool)
    q = torch.randn(1, 1, 4, 8)
    scores, loss = _index_loss(layer, x, q, k, visible, target, selected_only=True)
    ids = scores.detach().argsort(descending=True, stable=True)[..., :2]
    main_logits = torch.einsum("bthd,bshd->bths", q, k) / 8 ** 0.5
    weights = main_logits.gather(-1, ids.unsqueeze(2).expand(-1, -1, 4, -1)).softmax(-1).mean(2)
    expected = (weights * (weights.log() - scores.gather(-1, ids).log_softmax(-1))).sum(-1)
    torch.testing.assert_close(expected, loss)
    loss.sum().backward()
    assert layer.index_weight.weight.grad.isfinite().all()


def test_shared_indices_require_compatible_windows():
    cfg = GPTConfig(n_layer=4, dsa_top_k=4, dsa_index_pattern="FFSS", window_pattern="LS")
    with pytest.raises(ValueError, match="full windows"):
        bind_model_config(cfg)


def test_dsa_warmup_and_joint_gradient_routes():
    from nanochat.attention.dsa import DeepSeekSparseAttention
    from nanochat.attention_common import CausalSelfAttention
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=32, dsa_top_k=3)
    sparse = DeepSeekSparseAttention(cfg, 0)
    dense = CausalSelfAttention(cfg, 0)
    dense.load_state_dict(sparse.state_dict(), strict=False)
    x = torch.randn(2, 11, 32)
    cos = torch.ones(1, 11, 1, 4)
    args = (x, (cos, torch.zeros_like(cos)), (-1, 0), None)
    sparse.dense_warmup = True
    torch.testing.assert_close(sparse(*args), dense(*args), atol=2e-6, rtol=1e-5)
    sparse.dense_warmup = False
    sparse.kl_only_indexer = True
    sparse(*args).sum().backward()
    assert sparse.c_q.weight.grad.norm() > 0
    assert sparse.index_q.weight.grad is None
