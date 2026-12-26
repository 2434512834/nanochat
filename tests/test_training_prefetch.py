"""Serial RNG oracle, background packing, reservation bounds and CUDA lifetime."""

import random
from threading import Event, get_ident

import pytest
import torch

from nanochat import stage_prefetch as stage
from nanochat.rollout import stream_groups
from nanochat.training_routes.policy import _stage_trajectories


def test_twelve_groups_against_serial_oracle():
    def trial(depth, legacy=False):
        rng = random.Random(71)
        result = []
        for update in range(3):
            prompts = rng.sample(range(100), 4)
            later = Event()

            def collect(prompt, worker):
                if depth > 1 and prompt == prompts[0]:
                    assert later.wait(5)
                seeds = [worker.randrange(2**31) for _ in range(4)]
                later.set()
                return prompt, seeds

            result.extend(
                stream_groups(
                    prompts, collect, rng, depth, group_size=4, legacy_rng=legacy
                )
            )
            result.append(rng.random())
        return result, rng.getstate()

    serial = trial(0)
    for depth in (1, 2, 4):
        assert trial(depth) == serial
    legacy = trial(2, True)
    assert all(
        a[1] != b[1] for a, b in zip(serial[0], legacy[0]) if isinstance(a, tuple)
    )


@pytest.mark.parametrize("draws", [1, 3])
def test_sampler_contract_failure_rolls_back(draws):
    rng = random.Random(47)
    before = rng.getstate()
    with pytest.raises(ValueError, match="seed"):
        list(
            stream_groups(
                [0],
                lambda _, r: [r.randrange(2**31) for _ in range(draws)],
                rng,
                1,
                group_size=2,
            )
        )
    assert rng.getstate() == before


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(stage, "SUPPORTED", False)
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    owner = get_ident()
    original = stage.arrays

    def pack(plan):
        assert get_ident() != owner
        return original(plan)

    monkeypatch.setattr(stage, "arrays", pack)
    stats = {}
    assert [
        t.item()
        for _, t in stage.batches(
            ((i, stage.Matrix([[i]])) for i in range(7)), "cpu", stats=stats
        )
    ] == list(range(7))
    assert stats["batches"] == 7 and stats["consumer_wait_s"] >= 0
    with pytest.raises(ZeroDivisionError):
        stage.prepare_candidate(lambda x: 1 / x, 0).result()


@pytest.mark.parametrize("compact", [False, True])
def test_payload_budget(monkeypatch, compact):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "0")
    seq = ([1, 2], [3], [1]) if compact else ([1, 2], [-100, 3])
    groups = [("domain", [seq], [], [], 0)]
    monkeypatch.setenv("NANOCHAT_RLVR_REUSE_MIB", "0")
    assert _stage_trajectories(groups, "cpu") is None
    monkeypatch.setenv("NANOCHAT_RLVR_REUSE_MIB", "1")
    (rows,) = _stage_trajectories(groups, "cpu")
    assert tuple(t[0].tolist() for t in rows) == seq
    groups[0][1].append(([1] * 131072, [1]))
    assert _stage_trajectories(groups, "cpu") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_upload_close_and_fault(monkeypatch):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    monkeypatch.setenv("NANOCHAT_PREFETCH_H2D", "1")

    def plans(closed):
        try:
            for i in range(30):
                yield i, stage.Matrix([[i] * 64])
            raise RuntimeError("bad sample")
        finally:
            closed.set()

    with torch.cuda.stream(torch.cuda.Stream()):
        closed = Event()
        stream = stage.batches(plans(closed), "cuda")
        assert next(stream)[1].sum().item() == 0
        stream.close()
        assert closed.is_set()
        sums = []
        with pytest.raises(RuntimeError, match="bad sample"):
            for i, tensor in stage.batches(plans(Event()), "cuda"):
                sums.append(tensor.sum())
        assert torch.stack(sums).tolist() == [64 * i for i in range(30)]


@pytest.mark.parametrize("chunk", [None, 3])
def test_replay_candidate_and_eval(tmp_path, monkeypatch, chunk):
    from test_continual import setup
    from nanochat.training_routes.continual import create

    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")

    def train(enabled):
        monkeypatch.setenv("NANOCHAT_REPLAY_PREFETCH", enabled)
        monkeypatch.setenv("NANOCHAT_PREFETCH_EVAL", enabled)
        model, tok, path = setup(tmp_path, chunk=chunk)
        replay = create(path, model, tok, "base")
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
        x = torch.tensor([[1, 2, 3]])
        for _ in range(3):
            opt.zero_grad()
            model(x, x).backward()
            replay.mix()
            replay.step(opt)
            if enabled == "1":
                assert replay.candidate[2] is replay.sample()[1]
                replay.candidate[3].result()
        return model.state_dict(), replay.metadata()

    a, first = train("0")
    b, second = train("1")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert first == second
