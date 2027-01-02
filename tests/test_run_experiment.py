from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from runs import run_experiment


def test_migrated_yaml_resolves_native_geometry_and_stage_order():
    from scripts.model_scale import preview_model

    spec, plan, _ = run_experiment.load_plan(run_experiment.experiment_path("minimind3_zero.yaml"), "test")
    assert [entry["type"] for entry in plan] == ["normalize", "normalize", "base", "sft"]
    base, sft = plan[-2:]
    assert sft["parent"] == {"tag": base["tag"], "source": "base"}
    model = preview_model(base["parsed"], spec["expected_vocab_size"], "bfloat16")
    assert (model.config.n_layer, model.config.n_embd, model.config.n_head, model.config.n_kv_head) == (8, 768, 8, 4)
    assert model.config.ffn_hidden_dim == 2432
    assert model.rotary_capacity == 32768


@pytest.mark.parametrize("base_fails", [False, True])
def test_uses_exact_base_checkpoint_and_stops_on_failure(tmp_path, monkeypatch, base_fails):
    from nanochat import dataset

    path = tmp_path / "branch.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1, "name": "branch", "tokenizer_dir": "tokenizer",
        "stages": [
            {"id": "first", "type": "base", "data": "base-data"},
            {"id": "second", "type": "sft", "data": "sft-data", "init_from": "first"},
        ],
    }), encoding="utf-8")
    spec, plan, root = run_experiment.load_plan(path, "test")
    monkeypatch.setattr(run_experiment, "check_vocab", lambda *_: None)
    monkeypatch.setattr(dataset, "get_parquet_paths", lambda *_: ["data.parquet"])
    monkeypatch.setattr(run_experiment, "resolve_parent", lambda root, parent: SimpleNamespace(
        step=7, checkpoint_id="a" * 32, directory=Path(root) / parent["tag"],
    ))
    commands = []

    def call(argv, **kwargs):
        commands.append(argv)
        if base_fails:
            raise subprocess.CalledProcessError(3, argv)

    monkeypatch.setattr(run_experiment.subprocess, "run", call)
    if base_fails:
        with pytest.raises(subprocess.CalledProcessError):
            run_experiment.execute(spec, plan, root)
        assert len(commands) == 1
    else:
        run_experiment.execute(spec, plan, root)
        assert len(commands) == 2
        assert "--init-model-tag=branch-test-first" in commands[1]
        assert "--model-step=7" in commands[1]
        assert "--init-checkpoint-id=" + "a" * 32 in commands[1]
