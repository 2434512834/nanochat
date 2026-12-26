"""Hard selection and the optional, disposable checkpoint I/O path."""
from copy import deepcopy
from datetime import timedelta
from functools import partial
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import (
    CheckpointError, find_last_step, load_checkpoint, load_optimizer_checkpoint, save_checkpoint,
)
from nanochat.checkpoint_resume import validate_optimizer_shard
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes import checkpoint_probe, sampling
from nanochat.training_routes.parallel import StageGroup
from nanochat.training_routes.stage_optimizer import make_optimizer
from nanochat.training_routes.stage_options import stage_settings
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


def test_hard_draw_keeps_first_tie_across_blocks_and_rng(monkeypatch):
    monkeypatch.setattr(sampling, "_SCORE_BLOCK", 3)
    rng, control = random.Random(85), random.Random(85)
    data = list(range(12))
    order = control.sample(data, 8)
    args = SimpleNamespace(sampler="hard", hard_candidates=8)
    calls, blocks = [], []
    stack = torch.stack

    def record(values):
        blocks.append(len(values))
        return stack(values)

    def objective(x):
        assert not torch.is_grad_enabled()
        calls.append(x)
        return torch.tensor(5. if x in (order[2], order[5]) else -2.), None

    monkeypatch.setattr(torch, "stack", record)
    assert sampling.draw(data, rng, args, 1, objective) == order[2]
    assert rng.getstate() == control.getstate() and calls == order
    assert blocks == [3, 3, 2]


@pytest.mark.parametrize("invalid", [torch.nan, torch.inf, -torch.inf])
def test_nonwinner_and_only_candidate_must_be_finite(invalid):
    args = SimpleNamespace(sampler="hard", hard_candidates=10)
    for data in ([invalid], [1., -3., invalid]):
        with pytest.raises(ValueError, match="Nonfinite hard candidate"):
            sampling.draw(data, random.Random(1), args, 1, lambda x: (torch.tensor(x), None))


def _payload(group):
    tok = make_tokenizer()
    precision = dict(device="cpu", compute_dtype="float32")
    binding = dict(objective="cpt", settings={"sampler": "hard"})
    contract = dict(version=1, precision=precision, training=binding, world_size=group.size)
    resume = dict(contract=contract, completed=0, rank_states=[{"rank": i} for i in range(group.size)])
    meta = dict(**bind_model_config(small_config(tok)), precision_policy=precision, step=0,
                stage_training=dict(**binding, before={}), stage_resume=resume)
    weights = {"table": torch.arange(6.).reshape(2, 3)}
    state = dict(param_groups=[dict(params=[0], lr=.01)], state={},
                 stage_rng=dict(sampler=random.Random(5 + group.rank).getstate(),
                                cpu=torch.get_rng_state(), cuda=None))
    return weights, state, meta, tok


@pytest.mark.parametrize("kind", ["adamw", "cpu-adamw"])
@pytest.mark.parametrize("missing", ["exp_avg", "exp_avg_sq"])
def test_stage_missing_moment_rejected_before_publication_and_resume(tmp_path, monkeypatch, kind, missing):
    weights, shard, meta, tok = _payload(SimpleNamespace(rank=0, size=1))
    model = torch.nn.Module()
    model.register_parameter("table", torch.nn.Parameter(weights["table"]))
    model.register_parameter("unused", torch.nn.Parameter(torch.zeros(1)))
    optimizer = make_optimizer(model, SimpleNamespace(optimizer=kind, lr=.01))
    for step in (1, 2):
        model.table.grad = torch.ones_like(model.table)
        optimizer.step()
        shard.update(deepcopy(optimizer.state_dict()))
        meta["step"] = meta["stage_resume"]["completed"] = step
        if step == 1:
            save_checkpoint(tmp_path, step, model.state_dict(), shard, meta, tokenizer=tok)

    del shard["state"][0][missing]
    with pytest.raises(ValueError, match=missing):
        validate_optimizer_shard(meta, shard)
    with pytest.raises(CheckpointError, match=missing):
        save_checkpoint(tmp_path, 2, model.state_dict(), shard, meta, tokenizer=tok)
    for name in ("meta_000002.json", "model_000002.pt", "optim_000002_rank0.pt"):
        assert not (tmp_path / name).exists()
    assert find_last_step(tmp_path, purpose="resume") == 1

    # A legacy writer published this incomplete slot with a valid file manifest.
    with monkeypatch.context() as legacy:
        legacy.setattr("nanochat.training_ops.health.require_finite_state", lambda *args: None)
        save_checkpoint(tmp_path, 2, model.state_dict(), shard, meta, tokenizer=tok)
    assert find_last_step(tmp_path, purpose="model") == 2
    assert find_last_step(tmp_path, purpose="resume") == 1
    with pytest.raises(CheckpointError, match=missing):
        load_optimizer_checkpoint(tmp_path, 2, "cpu")
    with pytest.raises(CheckpointError, match=missing):
        load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    with pytest.raises(ValueError, match=missing):
        optimizer.load_state_dict(shard)


def test_probe_is_private_optional_and_does_not_touch_live_state(tmp_path, monkeypatch):
    group = SimpleNamespace(rank=0, size=1)
    weights, state, meta, tok = _payload(group)
    assert stage_settings(SimpleNamespace(checkpoint_preflight=True)) == {}
    original = tmp_path / "meta_000000.json"
    original.write_bytes(b"existing")
    read = checkpoint_probe.load_checkpoint_with_tokenizer
    seen = []

    def inspect(directory, *args, **kwargs):
        path = Path(directory)
        assert path.parent == tmp_path and path.name.startswith(".stage-io-")
        assert json.loads((path / original.name).read_text())["checkpoint_kind"] == "diagnostic"
        seen.append(path)
        return read(directory, *args, **kwargs)

    monkeypatch.setattr(checkpoint_probe, "load_checkpoint_with_tokenizer", inspect)
    before = torch.get_rng_state()
    checkpoint_probe.probe_stage_checkpoint(tmp_path, 0, weights, state, meta, tok, group)
    assert len(seen) == 1 and not seen[0].exists()
    assert list(tmp_path.iterdir()) == [original] and original.read_bytes() == b"existing"
    assert torch.equal(before, torch.get_rng_state()) and "checkpoint_policy" not in meta
    assert torch.equal(state["stage_rng"]["cpu"], before)


@pytest.mark.parametrize("failure", ["write", "model", "rng"])
def test_probe_cleans_up_io_and_content_failures(tmp_path, monkeypatch, failure):
    group = SimpleNamespace(rank=0, size=1)
    payload = _payload(group)
    read = checkpoint_probe.load_checkpoint_with_tokenizer

    def corrupt(*args, **kwargs):
        model, state, meta, tok = read(*args, **kwargs)
        if failure == "model":
            model["table"] = model["table"] + 1
        else:
            state["stage_rng"]["sampler"] = random.Random(9).getstate()
        return model, state, meta, tok

    def no_space(*args, **kwargs):
        raise OSError("no space")

    monkeypatch.setattr(checkpoint_probe, "load_checkpoint_with_tokenizer", corrupt)
    if failure == "write":
        monkeypatch.setattr(checkpoint_probe, "save_checkpoint", no_space)
    with pytest.raises((ValueError, OSError), match="no space|read-back mismatch"):
        checkpoint_probe.probe_stage_checkpoint(tmp_path, 0, *payload, group)
    assert not list(tmp_path.iterdir())


def _worker(rank, directory, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        group = StageGroup.__new__(StageGroup)
        group.rank, group.size, group.device = rank, 2, torch.device("cpu")
        examples, weights, total = sampling.hard_window(lambda _: rank + 1, 2, 3, int, group)
        assert examples == weights == [rank + 1] * 3 and total == 9

        def sample(_):
            if rank == 1:
                raise ValueError("bad candidate")
            return 5

        with pytest.raises(ValueError, match="Hard sampling failed on 1 rank"):
            sampling.hard_window(sample, 2, 3, int, group)
        payload = _payload(group)
        checkpoint_probe.probe_stage_checkpoint(directory, 0, *payload, group)
        read = checkpoint_probe.load_checkpoint_with_tokenizer

        def fail_peer(*args, **kwargs):
            if rank:
                raise OSError("unreadable shard")
            return read(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(checkpoint_probe, "load_checkpoint_with_tokenizer", fail_peer)
            with pytest.raises(ValueError, match="rank 1.*unreadable shard"):
                checkpoint_probe.probe_stage_checkpoint(directory, 0, *payload, group)
        assert group.total(1) == 2
    finally:
        dist.destroy_process_group()


def test_two_rank_errors_arrive_before_next_collective(tmp_path):
    directory = tmp_path / "output"
    directory.mkdir()
    torch.multiprocessing.spawn(_worker, args=(directory, (tmp_path / "store").as_uri()), nprocs=2)
    assert not list(directory.iterdir())


def _cpt_peer_fault(rank, root, kind):
    out = root / "out"
    argv = ["cpt", "--parallel=data", "--device=cpu", "--steps=3", "--save-every=1",
            "--accumulation-steps=2", "--optimizer", kind, "--output-dir", str(out),
            "--source-dir", str(root / "src"), "--source-step=0",
            "--train", str(root / "train"), "--validation", str(root / "val")]
    updates = []

    def observe(model, args):
        optimizer = make_optimizer(model, args)
        native = getattr(optimizer, "optimizer", optimizer)
        native.register_step_post_hook(lambda *_: updates.append(1))
        return optimizer

    def corrupt(directory, step, weights, state, *args, **kwargs):
        if step != 2:
            return save_checkpoint(directory, step, weights, state, *args, **kwargs)
        if rank == 1:
            state = deepcopy(state)
            del next(iter(state["state"].values()))["exp_avg_sq"]
        # Even the healthy writer must learn why its peer cannot publish.
        with pytest.raises(CheckpointError, match="rank 1.*exp_avg_sq"):
            save_checkpoint(directory, step, weights, state, *args, **kwargs)
        # Wait for rank zero to remove staging files. The reusable lock stays.
        dist.barrier()
        assert {p.name for p in out.glob("*_000002*")} <= {".step_000002.lock"}
        dist.barrier()
        # Recreate an old, correctly checksummed checkpoint with one bad shard.
        with pytest.MonkeyPatch.context() as legacy:
            legacy.setattr("nanochat.training_ops.health.require_finite_state", lambda *args: None)
            save_checkpoint(directory, step, weights, state, *args, **kwargs)
        raise SystemExit(75)

    init = dist.init_process_group
    for attempt in ("publish", "resume"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("WORLD_SIZE", "2")
            patch.setenv("RANK", str(rank))
            patch.setenv("LOCAL_RANK", str(rank))
            patch.setattr(dist, "init_process_group", partial(
                init, init_method=(root / attempt).as_uri(), rank=rank, world_size=2,
                timeout=timedelta(seconds=45),
            ))
            patch.setattr(stage_train, "make_optimizer", observe)
            if attempt == "publish":
                patch.setattr(sys, "argv", argv)
                patch.setattr(stage_train, "save_checkpoint", corrupt)
                with pytest.raises(SystemExit) as error:
                    stage_train.main("cpt")
                assert error.value.code == 75
            else:
                patch.setattr(sys, "argv", [*argv, "--resume-step=2"])
                with pytest.raises(ValueError, match="optimizer restore failed.*rank 1.*exp_avg_sq"):
                    stage_train.main("cpt")
            assert len(updates) == 2


@pytest.mark.parametrize("kind", ["adamw", "cpu-adamw"])
def test_cpt_missing_moment_on_peer_aborts_publish_and_resume(tmp_path, kind):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path / "src", 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    (tmp_path / "train").write_text('{"text":"abc"}\n{"text":"defgh"}\n', encoding="utf8")
    (tmp_path / "val").write_text('{"text":"ijk"}\n', encoding="utf8")
    torch.multiprocessing.spawn(_cpt_peer_fault, args=(tmp_path, kind), nprocs=2)
    out = tmp_path / "out"
    assert find_last_step(out, purpose="model") == 2
    step, rejected = find_last_step(out, purpose="resume", return_details=True)
    assert step == 1 and [item["step"] for item in rejected] == [2]
    assert "exp_avg_sq" in rejected[0]["reason"]
    assert not list(out.glob("*_000003*"))


def test_cpt_hard_window_and_probe_do_not_change_resumed_trajectory(tmp_path, monkeypatch):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    src = tmp_path / "src"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    args = ["cpt", "--source-dir", str(src), "--source-step=0", "--steps=2", "--device=cpu",
            "--sampler=hard", "--hard-candidates=3", "--accumulation-steps=2",
            "--example-storage=disk", "--data-guard=reject"]
    for name, rows in (("train", ["cat", "planet", "moving"]), ("validation", ["test"])):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"text": text}) + "\n" for text in rows), encoding="utf8")
        args += ["--" + name, str(path)]

    def run(out, *flags):
        monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(out), *flags])
        stage_train.main("cpt")

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full)
    with monkeypatch.context() as stop:
        polls = iter([False, True])

        class Stop:
            requested = property(lambda self: next(polls))

            def install(self):
                pass

            def restore(self):
                pass

        stop.setattr(stage_train, "StopSignals", Stop)
        with pytest.raises(SystemExit) as error:
            run(resumed, "--checkpoint-preflight")
        assert error.value.code == 130
    assert not (resumed / "meta_000000.json").exists()
    first = (resumed / "meta_000001.json").read_bytes()
    run(resumed, "--resume-step=1", "--checkpoint-preflight")
    assert first == (resumed / "meta_000001.json").read_bytes()
    assert not list(resumed.glob(".stage-io-*"))
    expected, expected_opt, _ = load_checkpoint(full, 2, "cpu", load_optimizer=True)
    actual, actual_opt, meta = load_checkpoint(resumed, 2, "cpu", load_optimizer=True)
    assert "checkpoint_preflight" not in meta["stage_training"]["settings"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_opt, expected_opt, atol=0, rtol=0)
