"""Hash-valid damaged fixtures. Exercise the three checkpoint boundaries independently."""
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from nanochat import checkpoint_manager as cm
from nanochat.optim import MuonAdamW
from test_base_four_step_resume import _exact
from test_checkpoint_manager import (
    base_resume_metadata, checkpoint_weights_fixture, make_tokenizer, optimizer_fixture, small_config,
)
from test_optimizer_state_regressions import _adam, _muon, _param


def _save(path, step, bad=None):
    tok = make_tokenizer()
    state = optimizer_fixture()
    if bad == "cast":
        state["state"][0]["exp_avg"] = torch.tensor([1e39], dtype=torch.float64)
    if bad == "variance":
        state["state"][0]["exp_avg_sq"].neg_()
    cm.save_checkpoint(path, step, checkpoint_weights_fixture(tok, float("nan") if bad == "model" else 1.),
                       state, {"model_config": asdict(small_config(tok)), **base_resume_metadata()},
                       tokenizer=tok)


@pytest.mark.parametrize("bad", ["cast", "variance", "model"])
def test_publish_failure_keeps_labels_and_previous(tmp_path, bad):
    _save(tmp_path, 1)
    cm.publish_checkpoint_labels(tmp_path, 1, final=True)
    labels = tmp_path / "labels.json"
    before = labels.read_bytes()
    with pytest.raises(cm.CheckpointError):
        _save(tmp_path, 2, bad)
    assert not (tmp_path / "meta_000002.json").exists()
    assert labels.read_bytes() == before
    assert cm.find_last_step(tmp_path, purpose="resume") == 1


def _legacy_fault(path, step, model):
    _save(path, step)
    name = f"model_{step:06d}.pt" if model else f"optim_{step:06d}_rank0.pt"
    data = torch.load(path / name, weights_only=True)
    if model:
        data["model_state_dict"]["smear_lambda"].fill_(float("inf"))
    else:
        slot = data["optimizer_state_dict"]["state"][0]
        slot["exp_avg"] = torch.tensor([1e39], dtype=torch.float64)
    torch.save(data, path / name)
    meta = path / f"meta_{step:06d}.json"
    record = json.loads(meta.read_bytes())
    for item in record["checkpoint_manifest"]["files"]:
        if item["path"] == name:
            item.update(cm._file_record(path / name))
    meta.write_text(json.dumps(record))


@pytest.mark.parametrize("valid", [True, False])
def test_selector_and_explicit_load_reject_bad_candidates(tmp_path, valid):
    if valid:
        _save(tmp_path, 1)
    _legacy_fault(tmp_path, 2, False)
    _legacy_fault(tmp_path, 3, True)
    if valid:
        step, rejected = cm.find_last_step(tmp_path, purpose="resume", return_details=True)
        assert step == 1 and [e["step"] for e in rejected] == [3, 2]
    else:
        with pytest.raises(cm.CheckpointError, match="No valid"):
            cm.find_last_step(tmp_path, purpose="resume")
    assert cm.find_last_step(tmp_path, purpose="model") == 2
    for step in (2, 3):
        with pytest.raises(cm.CheckpointError):
            cm.load_checkpoint(tmp_path, step, "cpu", load_optimizer=True)
        with pytest.raises(cm.CheckpointError):
            cm.publish_checkpoint_labels(tmp_path, step, final=True)


@pytest.mark.parametrize("kind", ["adamw", "muon"])
@pytest.mark.parametrize("bad", [1e39, float("nan"), float("-inf"), float("inf")])
def test_conversion_rejection_is_atomic(kind, bad):
    p = _param()
    opt = MuonAdamW([(_adam if kind == "adamw" else _muon)(p)])
    opt.step()
    before = deepcopy(opt.state_dict())
    saved = deepcopy(before)
    key = "exp_avg" if kind == "adamw" else "momentum_buffer"
    saved["state"][0][key] = torch.full_like(saved["state"][0][key], bad, dtype=torch.float64)
    with pytest.raises(ValueError, match=key):
        opt.load_state_dict(saved, require_initialized=True)
    _exact(opt.state_dict(), before)


@pytest.mark.parametrize("layout", ["same", "view", "partial", "disjoint", "cross", "muon"])
def test_independent_writes_after_reload(layout):
    def make():
        p, q = _param(), _param()
        return (p, q), MuonAdamW([_muon(p, q) if layout == "muon" else _adam(p, q)])

    _, source = make()
    source.step()
    saved = source.state_dict()
    a, b = saved["state"][0], saved["state"][0 if layout != "cross" else 1]
    storage = torch.full((32,), .25)
    if layout == "muon":
        a["momentum_buffer"] = storage.view(2, 4, 4)
        b["second_momentum_buffer"] = storage[2:10].view(2, 4, 1)
    else:
        offset = {"partial": 5, "disjoint": 16}.get(layout, 0)
        a["exp_avg"] = storage[:16].view(4, 4)
        b["exp_avg_sq"] = a["exp_avg"] if layout == "same" else storage[offset:offset+16].view(4, 4)
    ref = deepcopy(saved)
    for slot in ref["state"].values():
        for key, value in slot.items():
            if torch.is_tensor(value):
                slot[key] = value.clone()
    x, left = make()
    y, right = make()
    left.load_state_dict(saved)
    right.load_state_dict(ref)
    for i in range(1, 21):
        left.step()
        right.step()
        _exact(x, y)
        _exact(left.state_dict(), right.state_dict())
        if i == 4:
            left.load_state_dict(deepcopy(left.state_dict()))


@pytest.mark.parametrize("damage", ["missing", "version", "shape", "dtype", "range"])
def test_master_corruption_blocks_publication(tmp_path, damage):
    tok = make_tokenizer()
    state = optimizer_fixture()
    slot = state["state"][0]
    slot.update(master_weight=torch.ones(1), master_version=1, master_dtype=torch.bfloat16)
    if damage == "missing":
        del slot["master_weight"]
    elif damage == "version":
        slot["master_version"] = True
    elif damage == "shape":
        slot["master_weight"] = torch.ones(2)
    elif damage == "dtype":
        slot["master_weight"] = torch.ones(1, dtype=torch.bfloat16)
    else:
        slot["master_weight"].fill_(torch.finfo(torch.float32).max)
    with pytest.raises(cm.CheckpointError, match="master"):
        cm.save_checkpoint(tmp_path, 1, checkpoint_weights_fixture(tok, dtype=torch.bfloat16), state,
                           {"model_config": asdict(small_config(tok)), **base_resume_metadata()},
                           tokenizer=tok)
    assert not (tmp_path / "meta_000001.json").exists()


@pytest.mark.parametrize("damage", ["mismatch", "missing"])
def test_master_must_match_loaded_model_before_commit(damage):
    p = _param(torch.bfloat16)
    opt = MuonAdamW([_adam(p)])
    opt.step()
    before = deepcopy(opt.state_dict())
    saved = deepcopy(before)
    slot = saved["state"][0]
    if damage == "missing":
        for name in ("master_weight", "master_version", "master_dtype"):
            del slot[name]
    else:
        slot["master_weight"].add_(1)
    with pytest.raises(ValueError, match="master"):
        opt.load_state_dict(saved, require_initialized=True)
    _exact(opt.state_dict(), before)


@pytest.mark.parametrize("damage", ["age", "shape", "scalar", "dtype", "partial", "duplicate"])
def test_invalid_serialized_moments_cannot_publish(tmp_path, damage):
    state = optimizer_fixture()
    slot, group = state["state"][0], state["param_groups"][0]
    if damage == "age":
        slot["step"] = True
    elif damage == "shape":
        slot["exp_avg"] = torch.ones(2)
    elif damage == "scalar":
        slot["exp_avg"] = torch.tensor(1.)
    elif damage == "dtype":
        group["state_dtype"] = "float32"
        slot["exp_avg"] = torch.ones(1, dtype=torch.bfloat16)
    elif damage == "partial":
        del slot["exp_avg_sq"]
    else:
        group["params"].append(0)
    tok = make_tokenizer()
    with pytest.raises(cm.CheckpointError):
        cm.save_checkpoint(tmp_path, 1, checkpoint_weights_fixture(tok), state,
                           {"model_config": asdict(small_config(tok)), **base_resume_metadata()},
                           tokenizer=tok)
    assert not (tmp_path / "meta_000001.json").exists()


@pytest.mark.parametrize("dtype,limit,bad", [
    (torch.bfloat16, torch.finfo(torch.bfloat16).max, torch.finfo(torch.float32).max),
])
def test_master_dtype_sets_moment_range_at_publication(tmp_path, dtype, limit, bad):
    tok = make_tokenizer()
    state = optimizer_fixture()
    slot = state["state"][0]
    slot.update(master_weight=torch.ones(1), master_version=1, master_dtype=dtype)
    meta = {"model_config": asdict(small_config(tok)), **base_resume_metadata()}

    def publish(step, value):
        slot["exp_avg"].fill_(value)
        cm.save_checkpoint(tmp_path, step, checkpoint_weights_fixture(tok, dtype=dtype), state,
                           deepcopy(meta), tokenizer=tok)

    publish(1, limit)
    with pytest.raises(cm.CheckpointError, match="exp_avg"):
        publish(2, bad)
    assert not (tmp_path / "meta_000002.json").exists()
    assert cm.find_last_step(tmp_path, purpose="resume") == 1
    # Only the "param" policy casts moments to the low precision weight.
    state["param_groups"][0]["state_dtype"] = "float32"
    publish(3, bad)
    assert cm.find_last_step(tmp_path, purpose="resume") == 3
