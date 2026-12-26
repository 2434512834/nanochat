"""Managed entry points. All fixtures are local and excluded from capability evidence."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from nanochat import local_recipe
from nanochat.training_ops.admission import bind_mid_sources
from nanochat.training_ops.experiments import archive, catalog, query, resume_command
from nanochat.training_ops.mixture import adapt, compare_committed
from scripts import launch_text, sft_cycle, training_cycle
from scripts.text_inventory import bind_view
from test_checkpoint_manager import make_tokenizer


def _sources(root):
    spec = dict(seed=42, samples=4, field="source_id", weight_unit="samples", max_weight_error=0,
                data_quality={"near_method": "prefix"}, sources=[], weights={},
                coverage={"min_document_fraction": 1, "min_sample_fraction": 1})
    for key, task, n in [("chat", "conversation", 2), ("chars", "copy", 1), ("facts", "binding", 1)]:
        path = root / key
        path.mkdir(parents=True)
        spec["sources"].append(dict(id=key, kind="jsonl", path=str(path), task=task, origin="SYNTHETIC"))
        spec["weights"][key] = n
        for split in ("train", "dev"):
            with (path / (split + ".jsonl")).open("x", encoding="utf8") as out:
                for i in range(n):
                    name = f"{split}-{key}-{i}"
                    row = dict(sample_id=name, document_id=name, messages=[
                        dict(role="user", content=f"样例 {name}"),
                        dict(role="assistant", content=f"{task} {name} " + "答" * 18)])
                    print(json.dumps(row), file=out)
    return spec


@pytest.mark.parametrize("unit", ["inputs", "supervised", "samples"])
def test_recipe_preflight_and_commits(tmp_path, unit):
    spec = _sources(tmp_path)
    spec.update(weight_unit=unit, max_weight_error=.12)
    tok = make_tokenizer()
    frozen, selected, _ = local_recipe.build(spec, tok, 129)
    assert local_recipe.replay(frozen, tok, 129)[0] == selected
    assert all(v["supervised"] > 0 for v in frozen["source_audit"]["coverage"].values())
    actual = deepcopy(frozen["distribution"])
    assert compare_committed(frozen, actual)
    actual["source_id"]["facts"]["supervised"] -= 1
    with pytest.raises(ValueError, match="committed supervised"):
        compare_committed(frozen, actual)
    source = tmp_path / "chat/train.jsonl"
    source.write_bytes(source.read_bytes().replace(b"\n", b" \n"))
    with pytest.raises(ValueError, match="changed"):
        local_recipe.replay(frozen, tok, 129)


def test_constraints_explain_shortfall(tmp_path):
    spec = _sources(tmp_path)
    spec["source_limits"] = {"facts": {"min_documents": 2}}
    with pytest.raises(ValueError, match="facts.*missing=1"):
        local_recipe.build(spec, make_tokenizer(), 129)


def test_local_binding_rejects_conflicts_and_supports_two_spellings(tmp_path):
    tok = make_tokenizer()
    frozen, *_ = local_recipe.build(_sources(tmp_path), tok, 129)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(frozen))
    stage = dict(mode="sft", args=["--sft-dataset-path", "data/dialogue", "--chatcore-every=-1"])
    sft_cycle.bind(stage, path)
    assert "data/dialogue" not in stage["args"]
    spec = dict(stages=[dict(mode="base", args=["--depth=2", "--dataset-path", "data/base"]), stage])
    bind_view(spec, tmp_path, {})
    assert spec["stages"][0]["args"][-1] == f"--dataset-path={tmp_path / 'base'}"
    with pytest.raises(ValueError, match="mutually exclusive"):
        sft_cycle.check_inputs(stage["args"] + ["--reasoning-corpus=other"])
    for flag in ("--sft-test-tokens=1", "--reject-cross-split-duplicates"):
        with pytest.raises(ValueError, match="standalone"):
            sft_cycle.validate(dict(stage, args=stage["args"]+[flag]))
    with pytest.raises(ValueError, match="Unexpected"):
        bind_view(dict(stages=[dict(mode="base", args=["--dataset-path=my-data"])]), tmp_path, {})


def test_adaptation_is_bounded_and_rejects_holdouts(tmp_path):
    plan, *_ = local_recipe.build(_sources(tmp_path), make_tokenizer(), 129)
    observation = dict(split="dev", epoch=1, protocol="v1", recipe_sha256=plan["recipe_sha256"],
                       tokenizer=plan["tokenizer"], labels={})
    for name in plan["spec"]["weights"]:
        observation["labels"][name] = dict(quality_approved=True, loss=1, accuracy=.5, progress=.1,
                                           regression=float(name == "facts"), difficulty=.4, repeat=0,
                                           supervision=.6, coverage=.6)
    cfg = dict(enabled=True, max_change=.02, protected={"chat": .49})
    result = adapt(plan, observation, cfg)
    assert sum(result["weights"].values()) == pytest.approx(1)
    assert .49 <= result["weights"]["chat"] <= .52
    assert .25 < result["weights"]["facts"] <= .27
    with pytest.raises(ValueError, match="development"):
        adapt(plan, dict(observation, split="sealed_test"), cfg)
    with pytest.raises(ValueError, match="development"):
        adapt(plan, dict(observation, fixture=True), cfg)
    with pytest.raises(ValueError, match="protocol"):
        adapt(plan, observation, dict(cfg, protocol="other"))


def test_mid_replacement_binds_replay_aliases():
    mid = dict(stages=[dict(name="long", train="old", validation="old-val"),
                       dict(name="fusion", tasks={"long": "old"})])
    bind_mid_sources(mid, dict(long=dict(train="new", validation="new-val", long_type="native_document")))
    assert mid["stages"][1]["tasks"]["long"] == "new"
    with pytest.raises(ValueError, match="both"):
        bind_mid_sources(mid, dict(long=dict(train="new")))


def test_admission_nonzero_even_when_preview_succeeds(monkeypatch, capsys):
    from nanochat.training_ops import admission
    monkeypatch.setattr(admission, "offline", lambda _: None)
    monkeypatch.setattr(admission, "missing_assets", lambda _: [])
    monkeypatch.setattr(launch_text, "check_inputs", lambda *_: (_ for _ in ()).throw(ValueError("missing inputs")))
    with pytest.raises(SystemExit) as error:
        launch_text.main(["a800", "--no-teacher", "--preflight"])
    assert error.value.code == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "BLOCKED"
    assert any("MID" in s for s in report["blockers"])


def test_catalog_rebuild_archive_and_incomplete_tail(tmp_path):
    from nanochat.run_identity import RunRecorder
    folder = tmp_path / "test"
    with RunRecorder(folder, "sft", source_root=tmp_path) as run:
        run.log("update", step=1, valid_targets=8, nominal_tokens=32)
        run.log("finished", step=1, status="complete")
    for index in (tmp_path / "index.sqlite", tmp_path / "rebuilt.sqlite"):
        catalog(index, folder)
        row, = query(index)
        assert row["supervised_tokens"] == 8 and row["input_tokens"] == 32
        archive(index, run.run_id)
        assert not query(index)
        archive(index, run.run_id, False)
        assert query(index)[0]["status"] == "complete"
    with (run.directory / "events.jsonl").open("ab") as out:
        out.write(b'{"event":')
    catalog(index, folder)
    assert query(index)[0]["status"] == "incomplete"
    assert "--prepare" not in resume_command(["a800", "--prepare", "a", "b", "c", "--run"])


def test_evaluation_contract_excludes_fixtures_and_frozen_tests(tmp_path):
    from nanochat.training_ops.evaluation import bind_evaluation, read_evaluation
    meta = dict(step=4, checkpoint_id="id", tokenizer={"sha256": "e"*64}, model_config={"n_layer": 2})
    data = dict(task_id="copy", split="dev", protocol={"version": 1}, sampling={"temperature": 0},
                checkpoint_id="id", dataset_sha256="a"*64, status="complete", metrics={"accuracy": .5}, fixture=False)
    row = bind_evaluation(data, meta, "f"*64)
    artifact = tmp_path / f"evaluation-{local_recipe.digest(row)}.json"
    assert read_evaluation(artifact, row)["protocol"]["task_id"] == "copy"
    with pytest.raises(ValueError, match="changed"):
        read_evaluation(artifact, dict(row, metrics={"accuracy": 1}))
    for change in (dict(fixture=True), dict(split="sealed_test"), dict(checkpoint_id="another"),
                   dict(metrics={"accuracy": float("nan")})):
        with pytest.raises(ValueError):
            bind_evaluation(dict(data, **change), meta, "f"*64)


def test_offline_blocks_external_socket_events(monkeypatch):
    from nanochat.offline import _deny_external
    monkeypatch.setenv("NANOCHAT_DENY_EXTERNAL", "1")
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    for host in ("192.0.2.1", "2001:db8::1", "network.invalid"):
        with pytest.raises(PermissionError):
            _deny_external("socket.connect", (None, (host, 443)))
    _deny_external("socket.connect", (None, ("::1", 1234)))


def _epoch(root, tok, cfg, state, path, *, interrupt):
    from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
    from nanochat.model_config import bind_model_config
    import torch
    base = root / "base_checkpoints" / "mix"
    save_checkpoint(base, 0, state, None,
                    {**bind_model_config(cfg), "base_lr_scale": .015625, "training_schedule": {"total_batch_size": 128}},
                    tokenizer=tok)
    parent = dict(family="base", step=0, checkpoint_id=json.loads((base/"meta_000000.json").read_bytes())["checkpoint_id"])
    stage = dict(mode="sft", args=[
        "--device-type=cpu", "--compute-dtype=float32", "--attention-backend=sdpa", "--cuda-graph=off",
        "--device-batch-size=1", "--total-batch-size=128", "--eval-every=-1", "--eval-tokens=512",
        "--chatcore-every=-1", "--save-every=1", "--min-val-examples=1", "--min-val-targets=1",
        "--min-val-task-examples=1", "--isolate-conversations=1", "--reset-conversation-positions=1",
    ])
    sft_cycle.bind(stage, path)
    dest = root / "chatsft_checkpoints" / "mix"
    with training_cycle.base_directory(root):
        if interrupt:
            code = """
import os, runpy, sys
import nanochat.checkpoint_manager as manager
original = manager.save_checkpoint
def interrupted(directory, step, *args, **kwargs):
    original(directory, step, *args, **kwargs)
    if step == 2:
        os._exit(75)
manager.save_checkpoint = interrupted
runpy.run_module("scripts.chat_sft", run_name="__main__")
"""
            cmd = [sys.executable, "-c", code, *stage["args"], "--model-tag=mix", "--model-step=0",
                   "--num-iterations=-1", "--init-source=base", "--load-optimizer=0"]
            assert subprocess.run(cmd, timeout=180).returncode == 75
        step = training_cycle.train_direct(stage, dest, parent)
    assert step == 4
    return load_checkpoint_with_tokenizer(dest, step, torch.device("cpu"), load_optimizer=True)


def test_three_source_committed_epoch_and_two_plus_two(tmp_path, monkeypatch):
    from test_sft_trajectory import _assert_identical
    import torch
    from nanochat.gpt import GPT, GPTConfig
    tok = make_tokenizer()
    plan, _, _ = local_recipe.build(_sources(tmp_path), tok, 129)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(plan))
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NANOCHAT_OPS_PLAN", "NANOCHAT_TOKENIZER_SHA256"):
        monkeypatch.delenv(name, raising=False)
    for name, value in dict(NANOCHAT_TRAINING_OPS=str(Path("runs/training_ops_micro.json").resolve()),
                            NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1", TORCH_COMPILE_DISABLE="1").items():
        monkeypatch.setenv(name, value)
    cfg = GPTConfig(sequence_len=128, vocab_size=tok.get_vocab_size(), n_layer=2, n_head=4,
                    n_kv_head=2, n_embd=128, compute_dtype="float32", window_pattern="L")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(cfg)
        model.init_weights()
    state = model.state_dict()
    weights, optim, meta, _ = _epoch(tmp_path / "full", tok, cfg, state, path, interrupt=False)
    recovered, recovered_opt, resumed, _ = _epoch(tmp_path / "resumed", tok, cfg, state, path, interrupt=True)
    assert optim and any(not torch.equal(weights[k], v) for k, v in model.named_parameters())
    _assert_identical(weights, recovered)
    _assert_identical(optim, recovered_opt)
    for item in (meta, resumed):
        assert item["fixture"] is True
        assert item["monitor_state"]["step"] == 4
        assert item["budget_state"]["state"]["used"]["steps"] == 4
        shares = compare_committed(plan, item["sft_exposures"]["local_distribution"])
        assert set(shares) == {"chat", "chars", "facts"}
        assert item["sft_coverage"]["effective_targets"] == sum(
            row["supervised"] for row in plan["distribution"]["source_id"].values())


@pytest.mark.parametrize("explicit", [None, "0", 0])
def test_local_ordinal_is_not_shared_across_splits(tmp_path, explicit):
    spec = _sources(tmp_path)
    for split in ("train", "dev"):
        path = tmp_path / "chat" / (split + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if explicit is None:
            del rows[0]["sample_id"]
        else:
            rows[0]["sample_id"] = explicit
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tok = make_tokenizer()
    if explicit is not None:
        with pytest.raises(ValueError, match="cross-split sample_id"):
            local_recipe.build(spec, tok, 129)
    else:
        recipe, train, _ = local_recipe.build(spec, tok, 129)
        assert local_recipe.replay(recipe, tok, 129)[0] == train
