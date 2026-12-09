"""CUDA gates use actual device execution, with backend availability reported by pytest."""

import pytest
import torch

from chat.engine import KVCache
from chat.kv_cache import KVPagePool, PagedKVBatchView
from nanochat.model.flash_attention import (
    attention_backend,
    can_use_fa2_for,
    can_use_fa3_for,
    fa2_kvcache_ineligibility,
    flash_attn,
    trace_attention_dispatch,
)
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_adamw_optimizer, build_muon_optimizer
from nanochat.runtime.checkpoint_manager import (
    load_checkpoint,
    save_checkpoint,
)
from nanochat.runtime.checkpoint_metadata import serialize_gpt_config

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device("cuda")


def tiny_cuda_model(dtype):
    torch.manual_seed(431)
    with torch.device("cuda"):
        model = GPT(
            GPTConfig(sequence_len=16, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=64)
        ).train()
        model.compute_dtype = dtype
        model.init_weights(embedding_dtype=torch.float32)
    return model


@pytest.mark.parametrize(
    ("dtype", "optimizer_kind"),
    [
        (torch.float32, "adamw"),
        (torch.bfloat16, "muon"),
        (torch.float16, "adamw"),
    ],
)
def test_cuda_training_update_save_reload_and_infer(tmp_path, cuda, dtype, optimizer_kind):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("device does not support BF16")
    model = tiny_cuda_model(dtype)
    if optimizer_kind == "muon":
        optimizer = build_muon_optimizer(model, compile_optimizer=False)
    else:
        optimizer = build_adamw_optimizer(model, lr=0.002)
    ids = torch.tensor([[1, 2, 3, 4, 5]], device=cuda)
    before = model.lm_head.weight.detach().clone()
    with attention_backend("sdpa"):
        loss = model(ids[:, :-1], ids[:, 1:])
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=64.0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(loss)
        gradients = [
            parameter.grad for parameter in model.parameters() if parameter.grad is not None
        ]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        scaler.step(optimizer)
        scaler.update()
        assert not torch.equal(before, model.lm_head.weight)
        save_checkpoint(
            tmp_path,
            1,
            model.state_dict(),
            optimizer.state_dict(),
            {
                "step": 1,
                "model_config": serialize_gpt_config(model.config),
                "parent_checkpoint": None,
                "conversion_method": "fresh_init",
            },
        )
        weights, state, _ = load_checkpoint(tmp_path, 1, cuda, load_optimizer=True)
        fresh = tiny_cuda_model(dtype).eval()
        fresh.load_state_dict(weights, strict=True)
        assert state["state"]
        with torch.inference_mode():
            torch.testing.assert_close(fresh(ids), model.eval()(ids), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["sdpa", "fa2", "fa3"])
def test_cuda_dense_and_paged_prefill_decode(cuda, backend):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("device does not support BF16")
    if backend == "fa3" and not can_use_fa3_for(device=cuda, dtype=torch.bfloat16, head_dim=32):
        pytest.skip("native FA3 KV-cache kernel unavailable for this CUDA runtime")
    if backend == "fa2":
        reason = fa2_kvcache_ineligibility(device=cuda, dtype=torch.bfloat16, head_dim=32, page_size=256)
        if reason:
            pytest.skip(reason)
    model = tiny_cuda_model(torch.bfloat16).eval()
    config = model.config
    pool = KVPagePool(
        num_layers=1,
        num_pages=2,
        page_size=256,
        num_kv_heads=1,
        head_dim=32,
        device=cuda,
        dtype=torch.bfloat16,
    )
    handle = pool.new_request("cuda-gate")
    paged = PagedKVBatchView([handle])
    dense = KVCache(
        batch_size=1,
        num_heads=config.n_kv_head,
        seq_len=256,
        head_dim=32,
        num_layers=1,
        device=cuda,
        dtype=torch.bfloat16,
    )
    try:
        with (
            attention_backend(backend),
            trace_attention_dispatch() as routes,
            torch.inference_mode(),
        ):
            for values in ([1, 2, 3], [4], [5, 6]):
                ids = torch.tensor([values], device=cuda)
                paged.prepare_append(len(values))
                torch.testing.assert_close(
                    model(ids, kv_cache=dense), model(ids, kv_cache=paged), rtol=0.02, atol=0.02
                )
        assert handle.length == 6
        assert routes == {f"dense_{backend}", f"paged_{backend}"}
    finally:
        handle.close()
    assert pool.allocated_pages == 0


def test_cuda_fa2_full_attention_against_sdpa(cuda):
    if not can_use_fa2_for(device=cuda, dtype=torch.float16, head_dim=32):
        pytest.skip("native FA2 full-attention kernel unavailable for this CUDA runtime")
    q = torch.randn((1, 8, 2, 32), device=cuda, dtype=torch.float16)
    k = torch.randn((1, 8, 1, 32), device=cuda, dtype=torch.float16)
    v = torch.randn_like(k)
    with attention_backend("sdpa"):
        expected = flash_attn.flash_attn_func(q, k, v, causal=True)
    with attention_backend("fa2"), trace_attention_dispatch() as routes:
        actual = flash_attn.flash_attn_func(q, k, v, causal=True)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert routes == {"full_fa2"}
