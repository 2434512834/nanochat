"""Qwen4 PLE initialization against the published Transformers reference."""

import torch

from nanochat.ngram_embedding import LayerNgramEmbedding


def test_qwen4_ple_convolution_starts_at_zero():
    ple = LayerNgramEmbedding(37, 32, 128, None, num_streams=4)
    ple.reset_parameters()
    torch.testing.assert_close(ple.taps, torch.zeros_like(ple.taps))

