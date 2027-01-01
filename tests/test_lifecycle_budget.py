import json
from types import SimpleNamespace

import pytest
import torch

from eval.strict import training_hashes
from nanochat.training_routes.exposure import Exposure, document_coverage, supervision_report
from nanochat.training_routes.fairness import FairSampler
from nanochat.training_routes.pipeline_audit import audit_stage_splits, reward_sources
from scripts import launch_text, training_cycle
from scripts.mid_train import require_budget
from scripts.reward_train import calibration
from scripts.rlvr_train import learned_score


def test_formal_run_needs_measured_primary_budget(capsys):
    launch_text.main(["a800", "--dry-run", "--no-teacher"])
    info = json.loads(capsys.readouterr().out)
    assert info["mid_input_ceiling"] == 1740800 and info["mid_budget_error"]
    assert info["stages"][1]["planned_input_tokens"] == 34359738368
    assert next(s for s in info["stages"] if s["mode"] == "joint")["initial_trajectories"] == 16000
    launch_text.main(["a100", "--plan", "--no-teacher", "--mid-budget", "configs/training/mid_coverage.example.json"])
    spec = json.loads(capsys.readouterr().out)
    require_budget(spec)
    del spec["mid_training"]["supervision_budget"]["math"]["min_train_coverage"]
    with pytest.raises(ValueError, match="coverage"):
        require_budget(spec)


def test_replay_cannot_replace_primary():
    e = Exposure(4, domain_supervision=True, primary=True)
    e.register(["train", "replay"])
    e.record([(([1, 2, 3, 4], [1, 2, 3, 4]),)], splits=["replay"])
    args = SimpleNamespace(steps=2, min_supervised_tokens=4, min_train_tokens=1)
    windows = SimpleNamespace(documents=None)
    assert e.counts["train_full_length_sequences"] == 0
    assert supervision_report(e.counts, windows, None, args, 1)["primary_tokens"] == 0
    with pytest.raises(ValueError, match="Primary"):
        supervision_report(e.counts, windows, None, args, 2)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_coverage_matches_actual_distributed_draws(world):
    queues = [FairSampler(17) for _ in range(world)]
    docs = [0, 0, 1, 2, 2, 2, 3]
    seen = set()
    for step in range(12):
        actual = document_coverage([2, 3, 6, 7], queues[0], "train", step * world)
        assert actual["unique_documents"] == len(seen)
        assert actual["repeated_windows"] == max(0, step*world - len(docs))
        for rank, queue in enumerate(queues):
            seen.add(docs[queue.index("train", len(docs), rank, world)])


def test_coverage_advances_only_committed_prefix_and_drops_completed_pass(monkeypatch):
    from array import array
    from nanochat.training_routes import exposure

    lengths = [2, 5, 1, 3, 2, 2, 1, 6, 1, 4, 5]
    rows = [i for i, width in enumerate(lengths) for _ in range(width)]
    ends = array("Q", (sum(lengths[:i+1]) for i in range(len(lengths))))
    sampler = FairSampler(37)
    order = [sampler.index("train", len(rows)) for _ in rows]
    cache = {}
    lookups = []
    locate = exposure.bisect_right

    def counted(bounds, index):
        lookups.append(index)
        return locate(bounds, index)

    monkeypatch.setattr(exposure, "bisect_right", counted)
    for draws in (0, 1, 4, 4, 7, 16, 21, 31):
        result = document_coverage(ends, sampler, "train", draws, coverage=cache)
        unique = len({rows[i] for i in order[:draws]})
        assert result["unique_documents"] == unique
        assert result["repeated_documents"] == draws - unique
        assert result["dataset_coverage"] == unique / len(lengths)
        assert lookups == order[:draws]
    assert len(cache["train"].bits) == 2
    for draws in (len(rows), len(rows) * 3):
        result = document_coverage(ends, sampler, "train", draws, coverage=cache)
        assert result["unique_documents"] == len(lengths)
        assert not cache and len(lookups) == 31


def test_coverage_cache_rewind_source_replacement_and_resume():
    first, second = [2, 5, 8, 16], [1, 2, 9, 16]
    cache = {}
    for seed, name, ends, draws in ((41, "train", first, 13), (41, "replay", second, 4),
                                     (41, "train", first, 5), (41, "train", second, 6),
                                     (27, "train", second, 9), (41, "replay", second, 12)):
        sampler = FairSampler(seed)
        expected = document_coverage(ends, sampler, name, draws)
        assert document_coverage(ends, sampler, name, draws, coverage=cache) == expected
        assert document_coverage(ends, sampler, name, draws, coverage={}) == expected
    assert set(cache) == {"train", "replay"}
    progress = Exposure(4)
    progress.coverage.update(cache)
    resumed = Exposure(4, progress.counts.copy())
    assert not resumed.coverage


def test_cpt_commit_reuses_raw_supervised_weights_across_sources():
    examples = [(([0, 1, 2, 3], [-100, -100, 3, 4]),), (([2, 3, 4], [3, 4, 5]),)]
    splits = ["train", "replay"]
    baseline, reused = [Exposure(4, domain_supervision=True, primary=True) for _ in range(2)]
    for exposure in (baseline, reused):
        exposure.register(splits)
    baseline.record(examples, splits=splits)
    reused.record(examples, splits=splits, supervised_counts=[2, 3])
    assert baseline.counts == reused.counts
    assert reused.counts["supervised_tokens"] == 5 and reused.counts["fim_sequences"] == 1
    for counts in ([2], [True, 3], [5, 3], [-1, 3]):
        with pytest.raises(ValueError, match="supervision count"):
            reused.record(examples, splits=splits, supervised_counts=counts)


def test_reward_sources_participate_in_split_and_identity_checks(tmp_path):
    train, val = tmp_path/"fit", tmp_path/"validation"
    train.write_text('{"prompt":"secret"}')
    val.write_text('{"prompt":"dev"}')
    stage = dict(reward=dict(args=["--kind=outcome", "--train", str(train), "--validation", str(val)]))
    proxy, = reward_sources([stage])
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([proxy], [dict(messages="secret")])
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([proxy], [dict(messages="dev")])
    binding = audit_stage_splits([proxy])[proxy["name"]]
    assert len(training_hashes([proxy], [], None, [])) == 2
    head = dict(source="uid", kind="outcome", inputs=dict(binding.values()), accuracy=.75)
    training_cycle.verify_reward_inputs(head, proxy, binding, "uid")
    for bad in (dict(source="other"), dict(inputs={}), dict(accuracy=True)):
        with pytest.raises(ValueError):
            training_cycle.verify_reward_inputs(head | bad, proxy, binding, "uid")
    train.write_text('{"prompt":"changed"}')
    with pytest.raises(ValueError):
        training_cycle.verify_reward_inputs(head, proxy, binding, "uid")


def test_imported_reward_inventory(tmp_path):
    from nanochat.training_routes.admission import prompt_key
    from nanochat.training_routes.pipeline_audit import imported_reward
    path = tmp_path / "head.pt"
    stage = dict(args=["--online-reward", str(path)])
    torch.save(dict(prompts=[prompt_key("dev").hex()]), path)
    digest, prompts = imported_reward(stage)
    assert len(digest) == 64
    audit_stage_splits([], [dict(messages="other")], reward_prompts=prompts)
    with pytest.raises(ValueError, match="overlaps"):
        audit_stage_splits([], [dict(messages="dev")], reward_prompts=prompts)
    torch.save(dict(prompts=[]), path)
    with pytest.raises(ValueError):
        imported_reward(stage)


def test_process_empty_and_exact_calibration():
    assert learned_score(None, None, [], "", {"kind": "process"}, None) == 0
    stats = calibration(torch.zeros(4), torch.tensor([0., 0., 0., 1.]))
    assert stats["brier"] == stats["ece"] == .25


def test_sft_parent_verified_before_resume_or_reuse(tmp_path, monkeypatch):
    for step in (1, 2):
        (tmp_path / f"meta_{step:06d}.json").touch()
    history = {1: dict(checkpoint_id="one", source_checkpoint_id="base"),
               2: dict(checkpoint_id="two", source_checkpoint_id="one", sft_parent_id="base")}
    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint",
                        lambda directory, step, purpose: history[step])
    monkeypatch.setattr(training_cycle, "find_last_step", lambda *a, **kw: 2)
    training_cycle.verify_sft_parent(tmp_path, 2, "base")
    for steps in (2, 3):
        with pytest.raises(ValueError, match="promoted input"):
            training_cycle.train_direct(dict(mode="sft", steps=steps), tmp_path, dict(checkpoint_id="other"))
    history[2]["sft_parent_id"] = "other"
    with pytest.raises(ValueError, match="promoted input"):
        training_cycle.verify_sft_parent(tmp_path, 2, "base")


def test_preference_and_policy_fp64():
    from nanochat.training_routes.preference import preference_loss
    from nanochat.training_routes.policy import clipped
    from nanochat.training_routes.advantages import group_advantages
    import math
    p = torch.tensor([-2., -5.], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([-2.5, -4.], dtype=torch.float64)
    lengths = torch.tensor([2, 4])
    for method, ref in (("dpo", math.log1p(math.exp(-.3))),
                        ("ipo", (.5 - 2.5)**2), ("simpo", math.log1p(math.exp(.45)))):
        loss, _ = preference_loss(method, p, q, .2, lengths, .5)
        assert loss.item() == pytest.approx(ref, abs=1e-12)
        assert torch.autograd.gradcheck(lambda x: preference_loss(method, x, q, .2, lengths, .5)[0], (p,))
    adv = group_advantages(p.detach(), "rloo")
    assert adv.tolist() == [3., -3.]
    ratio = torch.tensor([1.8, .2], dtype=torch.float64)
    assert clipped(ratio.log(), torch.zeros_like(ratio), adv, .2, .28).tolist() == pytest.approx([-3.84, 2.4])


def test_two_rank_committed_coverage(tmp_path):
    import subprocess
    import sys
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from nanochat.checkpoint_manager import save_checkpoint, build_model
    from test_checkpoint_manager import make_tokenizer, small_config
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    model = GPT(cfg)
    model.init_weights()
    save_checkpoint(tmp_path/"src", 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    (tmp_path/"train").write_text('{"text":"abc"}\n{"text":"defgh"}\n')
    (tmp_path/"val").write_text('{"text":"ijk"}')
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                    "-m", "scripts.cpt_train", "--parallel=data", "--device=cpu", "--steps=2",
                    "--source-dir", str(tmp_path/"src"), "--source-step=0", "--output-dir", str(tmp_path/"out"),
                    "--train", str(tmp_path/"train"), "--validation", str(tmp_path/"val"), "--sampler=fair",
                    "--min-supervised-tokens=16", "--min-train-tokens=16", "--min-train-coverage=1"],
                   check=True, timeout=180)
    trained, _, meta = build_model(tmp_path/"out", 2, torch.device("cpu"), "eval")
    assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), trained.parameters()))
    budget = meta["stage_training"]["budget"]
    assert budget["unique_documents"] == 2 and budget["repeated_documents"] == 2
    assert budget["optimizer_update_tokens"] == 16 and budget["primary_tokens"] == 16
