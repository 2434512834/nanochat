import pytest
import torch

from nanochat.attention.delta_chunk import _blocks, chunk_delta
from nanochat.attention.linear import _decay_chunk


def _inputs(rate_width):
    generator = torch.Generator().manual_seed(415)
    shape = (2, 2, 16, 4)
    q, k, v = (torch.randn(shape, generator=generator) / 4 for _ in range(3))
    rates = -torch.rand((2, 2, 16, rate_width), generator=generator)
    ready = torch.arange(16)[None] >= torch.tensor([[5], [9]])
    keep = torch.arange(16)[None] != torch.tensor([[5], [9]])
    carry = torch.randn((2, 2, 4, 4), generator=generator)
    edited = torch.where(ready[:, None, :, None], rates, rates - 45)
    return q, k, v, rates, edited, ready, keep, carry


@pytest.mark.parametrize("rate_width", [1, 4])
def test_delta_decay_ignores_previous_document_in_reads_and_state(rate_width):
    q, k, v, rates, edited, ready, keep, carry = _inputs(rate_width)
    q, k, v = (part.transpose(1, 2) for part in (q, k, v))
    beta = torch.full((2, 16, 1, 2, 1), 0.6)

    def run(log_decay):
        log_decay = log_decay.transpose(1, 2).requires_grad_()
        output, state = _blocks(q, k.unsqueeze(2), v.unsqueeze(2), beta, log_decay, carry, keep, 16)
        visible = output[ready]
        gradient, = torch.autograd.grad(visible.square().sum() + state.square().sum(), log_decay)
        return visible, state, gradient

    prior, changed = run(rates), run(edited)
    for a, b in zip(prior, changed, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.count_nonzero(prior[2][~ready]) == 0


def test_linear_decay_ignores_previous_document_in_reads_and_state():
    q, k, v, rates, edited, ready, keep, carry = _inputs(4)

    def run(log_decay):
        log_decay = log_decay.requires_grad_()
        output, state = _decay_chunk(q, k, v, log_decay, carry, keep)
        visible = output.transpose(1, 2)[ready]
        gradient, = torch.autograd.grad(visible.square().sum() + state.square().sum(), log_decay)
        return visible, state, gradient.transpose(1, 2)

    prior, changed = run(rates), run(edited)
    for a, b in zip(prior, changed, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.count_nonzero(prior[2][~ready]) == 0


@torch.inference_mode()
def test_single_row_delta_prefill_caches_only_three_convolution_frames():
    length, heads, width = 64, 2, 4
    channels = 3 * heads * width
    raw = torch.zeros(1, length, channels)
    state = torch.zeros(1, heads, width, width)
    history = torch.zeros(1, 3, channels)
    decay = torch.full((1, length, heads, 1), -1.0)
    beta = torch.full((1, length, 1, heads), 0.6)
    taps = torch.ones(channels, 4)
    _, _, cached_frames = chunk_delta(raw, decay, beta, state, history, None, taps, state_only=True)
    assert cached_frames.shape == history.shape
    assert cached_frames.untyped_storage().nbytes() == cached_frames.nbytes


@pytest.mark.parametrize("length", [9, 17, 64])
@torch.inference_mode()
def test_input_dependent_scalar_gla_isolates_documents(length):
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(42)
    model = GPT(GPTConfig(sequence_len=length, vocab_size=64, n_embd=32, n_layer=2,
                          n_head=16, n_kv_head=16, attention_variant="gla", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.08)
    assert model.transformer.h[0].attn.key_dim == 1
    tokens = torch.randint(64, (2, length))
    docs = (torch.arange(length)[None] >= torch.tensor([[5], [min(39, length - 2)]])).long()
    options = dict(document_ids=docs, reset_document_positions=True)
    expected = model.eval()(tokens, **options)
    changed = model(torch.where(docs == 0, (tokens + 23) % 64, tokens), **options)
    torch.testing.assert_close(expected[docs == 1], changed[docs == 1], rtol=0, atol=0)
