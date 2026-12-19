import pytest
import torch

from nanochat.attention.fa2_train import GraphedTrainStep, training_backend, validate_mode
from nanochat.gpt import GPT, GPTConfig
from scripts.training_cli import base_parser


def test_defaults():
    args = base_parser().parse_args([])
    assert (args.fa2_mode, args.fa2_chunk_size) == ("full", 256)
    cfg = GPTConfig()
    assert training_backend(cfg, "cuda", torch.bfloat16, None) == "fa2"
    assert training_backend(cfg, "cpu", torch.float32, None) == "sdpa"
    assert training_backend(cfg, "cuda", torch.float16, "sdpa") == "sdpa"
    for mode in ("chunked", "merged-graph"):
        assert base_parser().parse_args(["--fa2-mode", mode]).fa2_mode == mode
        with pytest.raises(ValueError, match="continuous"):
            validate_mode(cfg, "fa2", mode, 64, True)


def make_model(mode):
    pytest.importorskip("flash_attn")
    torch.manual_seed(501)
    cfg = GPTConfig(sequence_len=144, n_layer=2, vocab_size=256, n_head=4, n_kv_head=2,
                    n_embd=128, compute_dtype="bfloat16")
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "fa2")
    validate_mode(cfg, "fa2", mode, 64, False)
    for layer in model.transformer.h:
        layer.attn.fa2_mode = mode
        layer.attn.fa2_chunk_size = 64
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=0.02)
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_packed_full():
    model = make_model("full")
    ids = torch.randint(256, (2, 137), device="cuda")
    docs = (torch.arange(137, device="cuda")[None, :] >= torch.tensor([[43], [62]], device="cuda")).long()
    logits = model(ids, document_ids=docs, reset_document_positions=True)
    torch.testing.assert_close(logits[0, 43:], model(ids[:1, 43:])[0], atol=0.002, rtol=0.02)
    logits.sum().backward()
    assert model.transformer.h[0].attn.c_q.weight.grad.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("mode", ["chunked", "merged-graph"])
def test_accumulation(mode):
    full, candidate = make_model("full"), make_model(mode)
    step = GraphedTrainStep(candidate, {}) if mode == "merged-graph" else None
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.001) for m in (full, candidate)]
    for _ in range(4):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for _ in range(2):
            x, y = torch.randint(256, (2, 2, 137), device="cuda")
            divisor = x.numel() * 2
            ref = full(x, y, loss_reduction="sum")
            (ref / divisor).backward()
            if step:
                got = step(x, y, divisor)
            else:
                got = candidate(x, y, loss_reduction="sum")
                (got / divisor).backward()
            torch.testing.assert_close(got, ref, rtol=0.0001, atol=0.001)
        for a, b in zip(full.parameters(), candidate.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad.float(), b.grad.float(), rtol=0.05, atol=0.00025)
        for opt in optimizers:
            opt.step()
