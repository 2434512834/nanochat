from scripts import minimind_train


def test_single_stage_uses_isolated_preparation_and_saved_resume_path(tmp_path, monkeypatch):
    isolated = tmp_path / "sft-isolated"
    isolated.mkdir()
    (isolated / "coverage.json").touch()
    (tmp_path / "sft-isolated-data.sha256").touch()
    env = {"MINIMIND_PROFILE": "zero", "MINIMIND_TAG": "audit"}

    fresh = minimind_train.stage_command("sft", tmp_path, env.copy(), [])
    assert f"--sft-dataset-path={isolated}" in fresh

    checkpoint = tmp_path / "checkpoints" / "chatsft_checkpoints" / "existing-sft"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta_000002.json").touch()
    calls = []

    def recorded_dataset(work, checkpoint_dir):
        calls.append((work, checkpoint_dir))
        return "sft"

    monkeypatch.setattr(minimind_train.workflow, "sft_dataset_name", recorded_dataset)
    resume = ["--resume-step=2", "--model-tag", "existing-sft"]
    resumed = minimind_train.stage_command("sft", tmp_path, env.copy(), resume)
    assert calls == [(tmp_path, checkpoint)]
    assert f"--sft-dataset-path={tmp_path / 'sft'}" in resumed

    explicit = ["--sft-dataset-path", str(tmp_path / "custom")]
    customized = minimind_train.stage_command("sft", tmp_path, env.copy(), [*resume, *explicit])
    assert customized[-2:] == explicit
    assert calls == [(tmp_path, checkpoint)]
