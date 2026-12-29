"""Ordered prefetch, bounded read-ahead, consumer replay and CUDA lifetime."""
from threading import Event, get_ident

import pytest
import torch

from nanochat.stage_prefetch import batches, pair_tensors
from scripts.chat_sft_core import ConversationPacker, training_batches


def test_bounded_stop_and_error(monkeypatch):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    seen = []
    full, closed = Event(), Event()
    owner = get_ident()

    def source():
        try:
            for i in range(20):
                assert get_ident() != owner
                seen.append(i)
                if i == 2:
                    full.set()
                yield i, None
        finally:
            closed.set()

    stream = batches(source(), "cpu")
    assert next(stream) == (0, None)
    assert full.wait(3) and seen == [0, 1, 2]
    stream.close()
    assert closed.is_set()

    def broken():
        yield 0, None
        raise ValueError("malformed example")

    stream = batches(broken(), "cpu")
    assert next(stream) == (0, None)
    with pytest.raises(ValueError, match="malformed example"):
        next(stream)


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("policy", ["bfd", "best_fit", "epoch_first"])
def test_sft_replay_and_accounting(monkeypatch, repeat, device, policy):
    data = [([i + 3] * 5, [0, 1, 1, 1, 1]) if i % 4 else None for i in range(21)]

    def make():
        return ConversationPacker(data, lambda item: item, 1, 8, 2, buffer_size=3, repeat=repeat,
                                  packing_policy=policy)

    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "4")
    reference, consumer = make(), make()
    stream = training_batches(consumer, device, include_document_ids=True, track_regions=True)
    for step in range(25):
        if step == 3:
            state = consumer.state_dict()
            stream.close()
            consumer = make()
            consumer.load_state_dict(state)
            stream = training_batches(consumer, device, include_document_ids=True, track_regions=True)
        expected, batch = next(reference, None), next(stream, None)
        assert reference.state_dict() == consumer.state_dict()
        if expected is None:
            assert batch is None
            break
        x, y, exposures, docs, regions = batch
        rows = torch.tensor(expected.rows)
        target = rows[:, 1:].masked_fill(~torch.tensor(expected.masks, dtype=torch.bool)[:, 1:], -1)
        assert torch.equal(x.cpu(), rows[:, :-1].int())
        assert torch.equal(y.cpu(), target)
        assert torch.equal(docs.cpu(), torch.tensor(expected.document_ids)[:, :-1].int())
        assert torch.equal(regions.cpu(), torch.tensor(expected.region_ids)[:, 1:])
        assert exposures == tuple(zip(expected.epoch_ids, expected.item_ids, expected.item_target_counts))
    stream.close()


def test_removed_fair_packing_policy_is_rejected():
    with pytest.raises(ValueError, match="Unknown SFT packing policy"):
        ConversationPacker([None], lambda item: item, 1, 8, 2, packing_policy="fair")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_order_across_slot_reuse(monkeypatch):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    source = ((i, pair_tensors([([i] * 16, [-100, i])])) for i in range(100))
    with torch.cuda.stream(torch.cuda.Stream()):
        values = [x.sum() + y.sum() for _, ((x, y),) in batches(source, "cuda")]
        assert torch.stack(values).cpu().tolist() == [17 * i - 100 for i in range(100)]


@pytest.mark.parametrize("shared", [True, False])
def test_high_low_watermarks(monkeypatch, shared):
    from nanochat import stage_prefetch as stage
    import time
    if shared and not stage.SUPPORTED:
        pytest.skip("Linux memfd required")
    monkeypatch.setattr(stage, "SUPPORTED", shared)
    monkeypatch.delenv("NANOCHAT_PREFETCH_BATCHES", raising=False)
    assert stage.depth("cuda") == 16
    assert stage.depth("cpu") == 0
    seen = []
    def source():
        for i in range(100):
            seen.append(i)
            yield i, None

    stream = stage._ordered(source(), stage.depth("cuda"), torch.device("cpu"))
    try:
        assert next(stream)[0] == 0
        deadline = time.monotonic()+5
        while len(seen)<16 and time.monotonic()<deadline:
            time.sleep(.01)
        time.sleep(.05)
        full = len(seen)-1
        assert full in (15,16)
        for i in range(1, full-4):
            assert next(stream)[0] == i
        time.sleep(.1)
        assert len(seen) == full+1
        assert next(stream)[0] == full-4
        deadline = time.monotonic()+5
        while len(seen)<full+13 and time.monotonic()<deadline:
            time.sleep(.01)
        assert len(seen) == full+13
    finally:
        stream.close()


def test_invalid_depth_cannot_enable_unlimited_prefetch(monkeypatch):
    from nanochat import stage_prefetch as stage
    from nanochat.prefetch import low_watermark

    assert [low_watermark(n) for n in (1, 2, 8, 16, 32)] == [0, 1, 2, 4, 8]
    for n in (-1, 0, 257):
        with pytest.raises(ValueError):
            low_watermark(n)
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "-1")
    with pytest.raises(ValueError):
        stage.depth("cuda")
