import pytest
import torch

from nanochat.attention.patterns import CLASSES
from nanochat.gpt import GPTConfig


def _attention(name, length, block_size):
    config = GPTConfig(sequence_len=length, n_layer=1, n_embd=32, n_head=4, n_kv_head=4,
                       attention_block_size=block_size, short_window=1)
    module = CLASSES[name](config, 0)
    if hasattr(module, "reset_attention_parameters"):
        module.reset_attention_parameters()
    return module


def _run(module, length, *, breaks=(), keys=None):
    absolute = torch.arange(length)
    boundaries = torch.tensor([0, *breaks])
    documents = torch.bucketize(absolute, boundaries[1:], right=True)
    positions = (absolute - boundaries[documents]).unsqueeze(0)
    visible = ((documents[:, None] == documents[None, :])
               & (absolute[:, None] >= absolute[None, :])).unsqueeze(0)
    queries = torch.zeros(1, length, module.n_head, module.head_dim)
    values = absolute.float()[None, :, None, None].expand_as(queries)
    return module.attend(None, queries, torch.zeros_like(queries) if keys is None else keys,
                         values, positions, visible)[0, :, :, 0]


def test_longnet_combines_dilated_heads_by_softmax_normalizer():
    output = _run(_attention("longnet", 8, 2), 8)
    # Head 0 uses local key 6 and dilated keys 0, 2, 4, 6. Head 1
    # does not participate in the dilated pattern at this even query.
    torch.testing.assert_close(output[6], torch.tensor([18 / 5, 6, 18 / 5, 6]))


def test_longformer_global_queries_and_keys_are_causal():
    output = _run(_attention("longformer", 12, 4), 12)
    torch.testing.assert_close(output[4], torch.full((4,), 2.0))   # Global query reads 0 through 4.
    torch.testing.assert_close(output[9], torch.full((4,), 5.25))  # Local keys 8, 9 and global keys 0, 4.


def test_bigbird_includes_random_past_blocks():
    longformer = _run(_attention("longformer", 16, 2), 16)
    bigbird = _run(_attention("bigbird", 16, 2), 16)
    # The fixed graph adds past blocks 5 and 6 at query 14.
    torch.testing.assert_close(longformer[14], torch.full((4,), 29 / 4))
    torch.testing.assert_close(bigbird[14], torch.full((4,), 62 / 7))


def test_reformer_content_hash_routes_to_past_collision_and_falls_back_to_self():
    module = _attention("reformer", 8, 2)
    module.hash_rotations.zero_()
    module.hash_rotations[0, ::2] = 1
    module.hash_rotations[1, 1::2] = 1
    keys = torch.zeros(1, 5, 4, 8)
    keys[:, 0, :, 0] = 1
    keys[:, 1, :, 0] = -1
    keys[:, 2, :, 1] = 1
    keys[:, 3, :, 1] = -1
    keys[:, 4, :, 0] = 1
    output = _run(module, 5, keys=keys)
    torch.testing.assert_close(output[1], torch.ones(4))
    torch.testing.assert_close(output[4], torch.zeros(4))
    assert _attention("reformer", 32, 2).hash_width > _attention("reformer", 32, 8).hash_width


def test_linformer_compresses_only_completed_blocks():
    module = _attention("linformer", 10, 4)
    with torch.no_grad():
        module.key_projection.fill_(0.25)
        module.value_projection.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    output = _run(module, 6)
    torch.testing.assert_close(output[3], torch.full((4,), 1.5))
    torch.testing.assert_close(output[4], torch.full((4,), 2.5))


def test_infini_reads_delta_memory_from_prior_segments():
    output = _run(_attention("infini", 8, 2), 6)
    torch.testing.assert_close(output[2], torch.full((4,), 1.25))
    torch.testing.assert_close(output[4], torch.full((4,), 2.625))


@pytest.mark.parametrize(("name", "scale"), [("linformer", 1.0), ("infini", 0.5)])
def test_completed_blocks_do_not_cross_document_boundaries(name, scale):
    output = _run(_attention(name, 12, 2), 10, breaks=(3, 7))
    torch.testing.assert_close(output[3], torch.full((4,), 3 * scale))
    torch.testing.assert_close(output[7], torch.full((4,), 7 * scale))
