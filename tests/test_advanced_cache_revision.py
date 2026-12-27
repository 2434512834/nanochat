import copy

import pytest
import torch

from advanced_llm.model import build
from test_advanced_architecture import small


@pytest.mark.parametrize("leaf", ["attention", "expert"])
@torch.no_grad()
def test_replaced_modules_in_a_model_copy_invalidate_only_its_cache(leaf):
    original = build(small(7), "cpu").eval()
    cloned = copy.deepcopy(original)
    prompt = torch.tensor([[1, 2, 3, 4]])

    cache = original.new_cache()
    original(prompt[:, :3], kv_cache=cache)
    copy_cache = cloned.new_cache()
    copy_cache.prefill(cache)
    with pytest.raises(ValueError, match="another model"):
        cloned(prompt[:, 3:], kv_cache=copy_cache)

    copy_cache.reset()
    cloned(prompt[:, :3], kv_cache=copy_cache)
    block = cloned.transformer.h[0]
    layer = block.attn.qkv if leaf == "attention" else block.mlp.experts[0].c_fc
    layer.load_state_dict(layer.state_dict())
    owner = copy_cache.state_owner
    with pytest.raises(ValueError, match="another model"):
        cloned(prompt[:, 3:], kv_cache=copy_cache)
    assert copy_cache.state_owner is owner and copy_cache.get_pos() == 3
    torch.testing.assert_close(original(prompt[:, 3:], kv_cache=cache), original(prompt)[:, 3:])
