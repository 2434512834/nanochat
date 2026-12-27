import time

import pytest
import torch

from nanochat.continuous_batch import InstructionBatch
from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from tests.test_gpu_two_stage import engine


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("size", [1, 2, 4, 8, 16])
def test_mixed_phases_and_request_ownership(size):
    runtime = InstructionRuntime(engine("cuda"), "two-pass-gpu-resident")
    eos = runtime.tokenizer.encode_special("<|assistant_end|>")
    execute = runtime.tokenizer.encode_special("<|execute|>")
    widths = []

    def diagnostic(ids, *, kv_cache, logits_mode):
        widths.append(len(ids))
        if ids.size(1) > 1:
            next_ids = ids[:, 3]
            # Retain distinct request-local state in physical KV storage across decode ticks.
            kv_cache.k_cache[0, :, 0, 0, 0] = (ids[:, 1] == execute).float()
        else:
            extra = (kv_cache.k_cache[0, :, 0, 0, 0] == 0) & (ids[:, 0] == 66)
            next_ids = torch.where(extra, 120, eos)
        kv_cache.advance(ids.size(1))
        logits = torch.full((len(ids), 1, runtime.tokenizer.get_vocab_size()), -1., device=ids.device)
        return logits.scatter_(2, next_ids.view(-1, 1, 1), 1.)

    runtime.model.forward = diagnostic
    scheduler = InstructionBatch(runtime, size, max_pending=size+2, show_understanding=True)
    requests = {scheduler.submit(chr(65+i), 4): chr(65+i) for i in range(size)}
    cancelled = scheduler.submit("x", 4)
    assert scheduler.cancel(cancelled)
    expired = scheduler.submit("y", 4, timeout=.1, submitted_at=time.monotonic()-1)
    received = {}
    for _ in range(12):
        received.update({e.request_id: e.result for e in scheduler.tick()})
    assert scheduler.take_errors() == {expired: "timeout"}
    assert set(received) == set(requests)
    assert not scheduler.active and not scheduler.pending
    for key, value in requests.items():
        assert received[key]["content"] == value
        assert received[key]["understanding"] == ("Bx" if value == "B" else value)
    assert max(widths) == size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_oom_clears_request_and_allows_retry():
    runtime = InstructionRuntime(engine("cuda"), "two-pass-gpu-resident")
    scheduler = InstructionBatch(runtime, 2)
    original = runtime.model.forward
    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("injected")
    runtime.model.forward = fail
    a, b = (scheduler.submit("复制A", 4) for _ in range(2))
    assert scheduler.tick() == []
    assert scheduler.take_errors() == {a: "out_of_memory", b: "out_of_memory"}
    assert not scheduler.active
    runtime.model.forward = original
    key = scheduler.submit("复制B", 4)
    scheduler.tick()
    if key in scheduler.active:
        assert scheduler.cancel(key)
    assert not scheduler.active
