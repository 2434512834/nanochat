import pytest
import torch

from nanochat.attention.fa2_train import configure_training_layers, preflight_packed_fa2, training_backend
from nanochat.gpt import GPT, GPTConfig
from scripts.training_cli import base_parser


def test_fa2_uses_full_sequence_only():
    parser = base_parser()
    args = parser.parse_args([])
    assert not hasattr(args, "fa2_mode")
    assert not hasattr(args, "fa2_chunk_size")
    cfg = GPTConfig()
    assert training_backend(cfg, "cuda", torch.bfloat16, None) == "auto"
    assert training_backend(cfg, "cuda", torch.bfloat16, "auto") == "auto"
    assert training_backend(cfg, "cpu", torch.float32, None) == "sdpa"
    with pytest.raises(SystemExit):
        parser.parse_args(["--fa2-mode=chunked"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_full_fa2_packed_forward_backward():
    pytest.importorskip("flash_attn")
    cfg = GPTConfig(sequence_len=144, n_layer=2, vocab_size=256, n_head=4,
                    n_kv_head=2, n_embd=128, compute_dtype="bfloat16")
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "fa2")
    assert preflight_packed_fa2(model, torch.device("cuda")) == len(set(model.window_sizes))
    configure_training_layers(model, base_parser().parse_args([]))
    ids = torch.randint(256, (2, 137), device="cuda")
    docs = (torch.arange(137, device="cuda")[None, :] >=
            torch.tensor([[43], [62]], device="cuda")).long()
    logits = model(ids, document_ids=docs)
    torch.testing.assert_close(logits[0, 43:], model(ids[:1, 43:])[0], atol=0.002, rtol=0.02)
    logits.sum().backward()
    assert model.transformer.h[0].attn.c_q.weight.grad.isfinite().all()
