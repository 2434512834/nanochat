from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from chat.engine import KVCache
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_muon_optimizer
from scripts.checkpoint.migrate_qkv import convert_tensors


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]),
])
def test_base_qkv_layouts_can_start_with_identical_seeded_weights(device):
    config = GPTConfig(sequence_len=8, vocab_size=64, n_layer=2, n_head=6, n_kv_head=2, n_embd=48)
    models = []
    for fused in (False, True):
        torch.manual_seed(731)
        with torch.device("meta"):
            model = GPT(replace(config, qkv_fusion=fused))
        model.to_empty(device=device)
        model.init_weights(embedding_dtype=torch.float32)
        models.append(model)
    expected = convert_tensors(models[0].state_dict(), config, fused=True)
    torch.testing.assert_close(models[1].state_dict(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(("heads", "kv_heads", "head_dim", "length"), [(2, 2, 8, 7), (4, 2, 6, 13), (8, 1, 4, 11)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_and_fused_qkv_model_gradients_and_cache(heads, kv_heads, head_dim, length, dtype):
    torch.manual_seed(4819)
    config = GPTConfig(
        sequence_len=length, vocab_size=32, n_layer=2, n_head=heads, n_kv_head=kv_heads, n_embd=heads * head_dim,
    )
    split, fused = [GPT(current).to(dtype) for current in (config, replace(config, qkv_fusion=True))]
    split.init_weights(embedding_dtype=dtype)
    with torch.no_grad():
        for block in split.transformer.h:
            # The default zero output projection would hide differences in attention.
            block.attn.c_proj.weight.normal_(std=0.1)
    fused.load_state_dict(convert_tensors(split.state_dict(), config, fused=True))
    ids = torch.randint(config.vocab_size, (2, length))
    tolerance = {"atol": 2e-6, "rtol": 2e-5} if dtype == torch.float32 else {"atol": 2e-3, "rtol": 0.02}
    outputs, input_gradients, gradients, cached_outputs, intermediates = [], [], [], [], []
    for model in (split, fused):
        model.train()
        with attention_backend("sdpa"):
            block = model.transformer.h[0]
            attn = block.attn
            modules = {"embedding": model.transformer.wte, "block": block, "attention": attn}
            if attn.qkv_fusion:
                modules["qkv"] = attn.c_qkv
            else:
                modules.update(q=attn.c_q, k=attn.c_k, v=attn.c_v)
            captured = {}
            with ExitStack() as hooks:
                for name, module in modules.items():
                    def capture(_module, _args, value, key=name, output=captured):
                        output[key] = value

                    hooks.callback(module.register_forward_hook(capture).remove)
                logits = model(ids)
            if attn.qkv_fusion:
                projection_values = captured.pop("qkv").split((attn.q_dim, attn.kv_dim, attn.kv_dim), dim=-1)
                captured.update(zip(("q", "k", "v"), projection_values, strict=True))
            embedding = captured.pop("embedding")
            intermediates.append(captured)
            outputs.append(logits)
            embedding.retain_grad()
            logits.float().square().mean().backward()
            input_gradients.append(embedding.grad)
            gradients.append({name: param.grad for name, param in model.named_parameters() if param.grad is not None})
            cache = KVCache(2, kv_heads, length, head_dim, config.n_layer, ids.device, dtype)
            model.eval()
            with torch.inference_mode():
                cached_outputs.append(torch.cat([
                    model(ids[:, :length - 1], kv_cache=cache),
                    model(ids[:, length - 1:], kv_cache=cache),
                ], dim=1))
            assert cache.get_pos() == length

    torch.testing.assert_close(outputs[1], outputs[0], **tolerance)
    torch.testing.assert_close(intermediates[1], intermediates[0], **tolerance)
    torch.testing.assert_close(input_gradients[1], input_gradients[0], **tolerance)
    torch.testing.assert_close(
        convert_tensors(gradients[1], config, fused=False), gradients[0], **tolerance,
    )
    torch.testing.assert_close(cached_outputs[1], cached_outputs[0], **tolerance)
    for cached, logits in zip(cached_outputs, outputs, strict=True):
        torch.testing.assert_close(cached, logits, **tolerance)


def test_fused_qkv_rejects_invalid_gqa_and_muon():
    with pytest.raises(ValueError, match="n_kv_head must divide"):
        GPT(GPTConfig(n_head=4, n_kv_head=3, n_embd=32, qkv_fusion=True))
    with torch.device("meta"):
        model = GPT(GPTConfig(n_head=4, n_kv_head=2, n_embd=32, n_layer=1, qkv_fusion=True))
    with pytest.raises(ValueError, match="qkv_fusion requires standard AdamW"):
        build_muon_optimizer(model)
