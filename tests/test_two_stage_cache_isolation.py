import pytest
import torch

from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from tests.test_gpu_two_stage import engine


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kv_heads", [1, 2])
@torch.inference_mode()
def test_reset_matches_fresh_logits_at_every_position(kv_heads):
    runtime = InstructionRuntime(engine("cuda", kv_heads), "two-pass-gpu-resident")
    model = runtime.model
    caches = [runtime.cache(64) for _ in range(3)]
    for i, cache in enumerate(caches[:2]):
        model(torch.full((1, 13 + i), 65+i, device="cuda"), kv_cache=cache)
        cache.reset()
        assert cache.get_pos() == 0 and cache.state_owner is None and cache.prev_embedding is None
        assert cache.prev_token is None and not cache.hybrid and not cache.pending_hybrid
        # A backend reading beyond the overwritten prefix will propagate the poison.
        cache.k_cache.fill_(float("nan"))
        cache.v_cache.fill_(float("nan"))
    p, s = runtime.frames["execute"]
    ids = torch.tensor([p + [97, 97] + s], device="cuda")
    for _ in range(4):
        position = caches[-1].get_pos()
        logits = [runtime.forward(ids, cache, position) for cache in caches[:2]]
        logits.append(model(ids, kv_cache=caches[-1], logits_mode="last"))
        for out in logits[:2]:
            torch.testing.assert_close(out, logits[-1], rtol=0, atol=0)
        assert len({c.get_pos() for c in caches}) == 1
        ids = logits[-1][:, -1].argmax(-1, keepdim=True)
