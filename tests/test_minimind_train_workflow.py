"""Verify MiniMind preparation and committed training stages."""

import json
from pathlib import Path
import os
import subprocess
from types import SimpleNamespace

import pytest

from nanochat import checkpoint_manager
from scripts import minimind_isolation, minimind_train, prepare_downloads


@pytest.mark.parametrize("legacy", [False, True])
def test_all_prepares_before_training_and_resumes_bound_dataset(tmp_path, monkeypatch, capsys, legacy):
    raw, work = tmp_path / "raw files", tmp_path / "work directory"
    raw.mkdir()
    checkpoints = work / "checkpoints"
    tag = "workflow-test"
    sft_tag = f"{tag}-sft"
    isolated = work / "sft-isolated"
    sft_data = work / "sft" if legacy else isolated
    questions = raw / "protected questions.jsonl"
    questions.write_text('{"question":"held out"}\n', encoding="utf-8")
    sources = {stage: raw / file for stage, file in (
        ("base", "pretrain_t2t_mini.jsonl"), ("sft", "sft_t2t_mini.jsonl"), ("rlaif", "rlaif.jsonl"),
    )}
    raw_coverage = {"single_turn": {"rows": 1}, "reasoning": {"rows": 1},
                    "tools": {"rows": 1, "complete_tool_episodes": 1}}
    isolated_coverage = {**raw_coverage, "tools": dict(raw_coverage["tools"])}
    events, training, committed, saved_data = [], [], {}, {}

    def resolve_sources(source, profile, *, include_rlaif):
        assert (source, profile) == (raw, "minimind-mini")
        return {key: path for key, path in sources.items() if include_rlaif or key != "rlaif"}

    def verify_prepared(directory, source, tokenizer=None, *, binding, require_existing_binding=False):
        assert directory.is_dir() and source == sources[directory.name].name
        assert tokenizer == (work / "tokenizer" if directory.name == "sft" else None)
        if require_existing_binding:
            assert binding.is_file()
        binding.touch()
        events.append(f"verify-{directory.name}")
        return {"coverage": {"train": raw_coverage}}

    def isolate(directory):
        assert directory == work
        isolated.mkdir(exist_ok=True)
        (work / "sft-isolated-data.sha256").touch()
        events.append("isolate")
        return {"coverage": {"train": isolated_coverage}, "removed_sample_ids": {"train": [], "val": []}}

    def verify_rlaif(directory, source_sha256, *, protect_sft_val, protect_questions):
        assert (directory, source_sha256) == (work / "rlaif", minimind_train.workflow.PINS["rlaif.jsonl"])
        assert (protect_sft_val, protect_questions) == (isolated, questions)
        events.append("verify-rlaif")

    def save_checkpoint(family, model, data, *, step=2, final=True):
        folder = "base_checkpoints" if family == "base" else "chatsft_checkpoints"
        directory = checkpoints / folder / model
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"meta_{step:06d}.json").touch()
        saved_data[directory, step] = data
        if final:
            (directory / "labels.json").write_text(json.dumps({"final": {"step": step}}), encoding="utf-8")
            committed[model] = SimpleNamespace(directory=directory, checkpoint_id=f"{model}-id", step=step)

    def final_checkpoint(root, family, model, tokenizer, *, parent_id, data_dir, binding):
        assert (root, tokenizer) == (checkpoints, work / "tokenizer")
        assert data_dir == (work / "base" if family == "base" else sft_data)
        assert binding == work / f"{data_dir.name}-data.sha256" and binding.is_file()
        assert parent_id == (None if family == "base" else f"{tag}-id")
        return committed.get(model)

    def run_child(argv, *, env, check, **_kwargs):
        assert check
        _, dash_m, module, *flags = argv
        assert dash_m == "-m"
        events.append(module)
        if module in {"scripts.prepare_minimind", "scripts.tok_train", "scripts.prepare_downloads"}:
            output = "--output-dir" if module == "scripts.tok_train" else "--output"
            Path(flags[flags.index(output) + 1]).mkdir(exist_ok=True)
            if module == "scripts.prepare_downloads":
                assert "--rollout-only" in flags
                assert flags[-4:] == ["--protect-sft-val", str(isolated), "--protect-questions", str(questions)]
            return
        if module == "scripts.minimind_workflow":
            action, receipt, profile, checkpoint_id, step, *_ = flags
            assert (action, profile, checkpoint_id, step) == ("verify-evaluation", "zero", f"{sft_tag}-id", "2")
            if json.loads(Path(receipt).read_bytes())["nanochat_checkpoint"] != checkpoint_id:
                raise minimind_train.subprocess.CalledProcessError(2, argv)
            return
        assert module in {"scripts.base_train", "scripts.chat_sft"}
        assert env["NANOCHAT_OFFLINE"] == "1" and "--attention-backend=fa2" in flags
        family = "base" if module == "scripts.base_train" else "sft"
        model, data = (tag, work / "base") if family == "base" else (sft_tag, sft_data)
        assert f"--model-tag={model}" in flags
        option = "--dataset-path" if family == "base" else "--sft-dataset-path"
        assert f"{option}={data}" in flags
        training.append((module, flags))
        save_checkpoint(family, model, data)

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(checkpoints))
    monkeypatch.setenv("MINIMIND_TAG", tag)
    monkeypatch.setenv("MINIMIND_ATTENTION_BACKEND", "fa2")
    monkeypatch.setenv("MINIMIND_OFFICIAL_DIR", str(tmp_path / "unavailable"))
    monkeypatch.delenv("MINIMIND_TOKENIZER_TRAIN_DATA", raising=False)
    monkeypatch.setattr(minimind_train.workflow, "resolve_minimind_training_sources", resolve_sources)
    monkeypatch.setattr(minimind_train.workflow, "verified_prepared", verify_prepared)
    monkeypatch.setattr(minimind_train.workflow, "final_checkpoint", final_checkpoint)
    monkeypatch.setattr(minimind_isolation, "isolate_sft", isolate)
    monkeypatch.setattr(prepare_downloads, "verify_prepared_rlaif", verify_rlaif)
    monkeypatch.setattr(minimind_train.subprocess, "run", run_child)
    monkeypatch.setattr(checkpoint_manager, "find_last_step", lambda _directory, *, purpose: 1)
    monkeypatch.setattr(checkpoint_manager, "_read_metadata", lambda directory, step: {
        "user_config": {"sft_dataset_path": str(saved_data[directory, step])},
    })

    def launch(**options):
        args = SimpleNamespace(raw=raw, work=work, profile="zero", resume=False,
                               prepare_only=False, prepare_rlaif=False,
                               rlaif_protected_questions=None, evaluate=False)
        vars(args).update(options)
        return minimind_train.run_all(args, os.environ.copy())

    launch(prepare_only=True, prepare_rlaif=True, rlaif_protected_questions=questions)
    assert "Verified MiniMind zero training inputs" in capsys.readouterr().out
    assert events.index("verify-sft") < events.index("isolate") < events.index("scripts.prepare_downloads")
    assert events.index("scripts.prepare_downloads") < events.index("verify-rlaif")
    assert not training

    if legacy:
        save_checkpoint("base", tag, work / "base")
        save_checkpoint("sft", sft_tag, sft_data, step=1, final=False)
    else:
        isolated_coverage["tools"]["complete_tool_episodes"] = 0
        with pytest.raises(ValueError, match="complete executable tool coverage"):
            launch(resume=True)
        assert not training
        isolated_coverage["tools"]["complete_tool_episodes"] = 1

    events.clear()
    launch(resume=True)
    assert f"Final MiniMind zero checkpoint at step 2 ({sft_tag}-id)" in capsys.readouterr().out
    sft_flags = training[-1][1]
    if legacy:
        assert [module for module, _ in training] == ["scripts.chat_sft"]
        assert "isolate" not in events and "--resume" in sft_flags
        assert not any(flag.startswith("--init-") for flag in sft_flags)
    else:
        assert [module for module, _ in training] == ["scripts.base_train", "scripts.chat_sft"]
        assert events.index("verify-sft") < events.index("isolate") < events.index("scripts.base_train")
        assert sft_flags[-2:] == ["--init-checkpoint-id", f"{tag}-id"]

    training.clear()
    events.clear()
    launch(resume=True)
    assert capsys.readouterr().out.count("already has a verified final checkpoint") == 2
    assert "scripts.tok_train" in events
    assert not training

    if not legacy:
        weights = tmp_path / "fixture.pth"
        weights.touch()
        monkeypatch.setenv("MINIMIND_ZERO_WEIGHTS", str(weights))
        (work / "dialogue.json").write_text('{"nanochat_checkpoint":"another-checkpoint"}', encoding="utf-8")
        with pytest.raises(subprocess.CalledProcessError) as failure:
            launch(resume=True, evaluate=True)
        assert failure.value.returncode == 2
        assert "scripts.minimind_workflow" in events and not training
