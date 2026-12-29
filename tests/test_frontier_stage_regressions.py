"""Regressions across the MID budget and finite local SFT transition."""
import json
from itertools import takewhile
from types import SimpleNamespace

import pytest

from nanochat.training_routes.exposure import Exposure, supervision_report
from scripts import launch_text, sft_cycle, training_cycle
from scripts.prepare_formal_data import mid_rows
from scripts.training_cli import sft_parser
from test_frontier_mid_sft import _recipe


@pytest.mark.parametrize("count", [63, 64, 65])
def test_mid_group_boundary_counts_multiturn_documents_after_exclusions(tmp_path, count):
    # Exclusions are measured *after* dialogue turns have been stripped and joined.
    docs = [[f"问 {i}", f"答 {i}"] for i in range(count)]
    for topic, group in (
        ("film", docs[:31]),
        ("music", [["  问 0 ", "答 0"], ["held", "out"], *docs[31:62]]),
        ("travel", [["   "], ["held ", " out"], *docs[62:]]),
    ):
        root = tmp_path / topic
        root.mkdir()
        rows = [{"messages": [{"message": turn} for turn in turns]} for turns in group]
        (root / "train.json").write_text(json.dumps(rows), encoding="utf-8")
    seen = {"held\nout"}
    rows = list(takewhile(lambda row: row[0] in {"knowledge", "long"}, mid_rows(tmp_path, False, seen)))
    expected = ["\n".join(turns) for turns in docs]
    assert [text for kind, text in rows if kind == "knowledge"] == expected
    groups = [text for kind, text in rows if kind == "long"]
    assert groups == (["\n\n".join(expected[:64])] if count >= 64 else [])
    assert seen == {"held\nout", *expected}


def test_restored_primary_floor_ignores_replay_and_masked_tokens():
    # Two distinct train windows belong to the same physical document.
    windows = SimpleNamespace(documents={"train": [2], "replay": [1, 2]})
    policy = SimpleNamespace(steps=2, accumulation_steps=2, min_supervised_tokens=12,
                             min_train_tokens=4, min_train_coverage=1, max_train_repeat_ratio=.5)
    primary = (([1, 2, 3, 4], [-100, -100, 3, 4]),)
    replay = (([5, 6, 7, 8], [5, 6, 7, 8]),)
    first = Exposure(4, domain_supervision=True, primary=True)
    first.register(windows.documents)
    first.record([primary, replay], splits=["train", "replay"])
    resumed = Exposure(4, saved=first.counts, domain_supervision=True, primary=True)
    resumed.register(windows.documents)
    resumed.record([replay, primary], splits=["replay", "train"])
    assert first.counts["sequences"] == 2
    report = supervision_report(resumed.counts, windows, None, policy, 2)
    assert (report["consumed_tokens"], report["masked_tokens"], report["supervised_tokens"]) == (16, 4, 12)
    assert report["primary_tokens"] == 4 and report["effective_batch_tokens"] == 6
    assert report["sources"]["train"]["repeated_windows"] == 0
    assert (report["repeated_documents"], report["repeat_ratio"]) == (1, .5)
    for key, limit, message in (("min_train_tokens", 5, "Primary CPT supervision"),
                                ("max_train_repeat_ratio", .49, "repeat ratio")):
        with pytest.raises(ValueError, match=message):
            supervision_report(resumed.counts, windows, None, SimpleNamespace(**(vars(policy) | {key: limit})), 2)


def test_12k_whole_sequences_must_also_fill_the_microbatch(tmp_path, capsys):
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"base": {"global_batch_tokens": 245760, "input_tokens": 737280}}))
    args = ["a800", "--dry-run", "--no-teacher", "--base-context=12288",
            "--stage-budgets", str(path)]
    launch_text.main([*args, "--base-microbatch=2"])
    plan = json.loads(capsys.readouterr().out)
    base = next(s for s in plan["stages"] if s["mode"] == "base")
    assert (base["steps"], base["accumulation_steps"], base["planned_input_tokens"]) == (3, 10, 737280)
    # 20 whole sequences per step, but no integral number of batches of three.
    with pytest.raises(SystemExit) as error:
        launch_text.main([*args, "--base-microbatch=3"])
    assert error.value.code == 2
    assert "total_batch_size (245760) must be a multiple" in capsys.readouterr().err


@pytest.mark.parametrize("family,option,reason", [
    ("3090", "--sft-steps=1", "Do not combine --sft-steps"),
    ("a800", "--stage-budgets", "cannot use a fixed SFT budget"),
])
def test_launch_rejects_fixed_limits_for_frozen_epoch(tmp_path, capsys, family, option, reason):
    _, _, path = _recipe(tmp_path, 4096)
    budget = tmp_path / "budget.json"
    budget.write_text(json.dumps({"sft": {"updates": 1}}))
    override = [option, str(budget)] if option == "--stage-budgets" else [option]
    with pytest.raises(SystemExit) as error:
        launch_text.main([family, "--plan", "--no-teacher", "--sft-local-recipe", str(path), *override])
    output = capsys.readouterr()
    assert error.value.code == 2 and reason in output.err


@pytest.fixture
def frozen_epoch(tmp_path):
    _, plan, path = _recipe(tmp_path)
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, path)
    targets = plan["coverage"]["supervised_tokens"]
    digest = plan["recipe_sha256"]
    saved = dict(step=2, committed_examples=4, committed_targets=targets, data_fingerprint=digest,
                 config=dict(num_iterations=-1, sampling_recipe_sha256=digest))
    coverage = dict(committed_examples=4, effective_targets=targets, rejected_seen=0)
    meta = dict(checkpoint_id="final", sft_resume=saved, sft_coverage=coverage,
                sft_final_eval_required=True, sft_exposures=dict(local_distribution=plan["distribution"]))
    return stage, meta


@pytest.mark.parametrize("section,key,value", [
    ("sft_resume", "data_fingerprint", "another-epoch"),
    ("sft_resume", "step", 1),
    ("sft_resume", "committed_examples", 3),
    ("sft_resume", "committed_targets", 1),
    ("sft_coverage", "rejected_seen", 1),
])
def test_local_completion_refuses_inconsistent_resume_counters(frozen_epoch, section, key, value):
    stage, meta = frozen_epoch
    assert sft_cycle.complete(stage, meta, 2)
    meta[section][key] = value
    with pytest.raises(ValueError, match="identity or committed counts"):
        sft_cycle.complete(stage, meta, 2)


def test_finite_epoch_waits_for_evaluation_at_committed_step(frozen_epoch, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_campaign import sft_quality_fixture

    stage, meta = frozen_epoch
    quality_meta, report = sft_quality_fixture(2, "final", meta["sft_resume"]["data_fingerprint"])
    meta["sft_eval_protocol"] = quality_meta["sft_eval_protocol"]
    meta["sft_resume"]["lr_total_steps"] = 2
    meta["sft_resume"]["config"].update(quality_meta["sft_resume"]["config"])
    output = tmp_path / "local"
    output.mkdir()
    (output / "meta_000002.json").touch()
    parent = dict(family="base", step=0)
    calls = []
    monkeypatch.setattr(training_cycle, "find_last_step", lambda *a, **kw: 2)
    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint", lambda *a, **kw: meta)

    def record(module, args):
        assert module == "chat_sft"
        parsed = sft_parser().parse_args(args)
        calls.append((parsed.num_iterations, parsed.resume_step, parsed.model_step))

    monkeypatch.setattr(training_cycle, "execute", record)
    with pytest.raises(ValueError, match="final evaluation and publication before promotion"):
        training_cycle.train_direct(stage, output, parent)
    assert calls == [(-1, 2, None)]
    training_cycle.publish(output / "sft_eval_000002.json", dict(report, validation={}))
    with pytest.raises(ValueError, match="positive counts and qualification"):
        training_cycle.train_direct(stage, output, parent)
    training_cycle.publish(output / "sft_eval_000002.json", report)
    training_cycle.publish(output / "labels.json", {"final": {"step": 2, "checkpoint_id": "final"}})
    monkeypatch.setattr(training_cycle, "resolve_checkpoint", lambda *a, **kw: SimpleNamespace(step=2, metadata=meta))
    assert training_cycle.train_direct(stage, output, parent) == 2
    assert calls == [(-1, 2, None)]
