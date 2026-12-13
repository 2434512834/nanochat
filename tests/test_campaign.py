import json
import hashlib
from types import SimpleNamespace

import torch

import pytest

import nanochat.campaign as campaign_module
from nanochat.campaign import Campaign, CampaignError, choose_resumable


HASH = "a" * 64
TOKENIZER = "b" * 64


def make_campaign(root, *, mode="fresh", quality_policy=None):
    campaign = Campaign(root)
    with campaign.locked():
        campaign.open(mode=mode, model_tag="d1", base_steps=2, sft_steps=2,
                      settings_sha256=HASH, dataset_sha256=HASH,
                      tokenizer_sha256=TOKENIZER, quality_policy=quality_policy)
    return campaign


def write_checkpoint(root, phase, step, run_id, checkpoint_id, **metadata):
    folder = "base_checkpoints" if phase == "base" else "chatsft_checkpoints"
    directory = root / folder / "d1"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"meta_{step:06d}.json").write_text(json.dumps({
        "step": step, "checkpoint_id": checkpoint_id,
        "tokenizer": {"sha256": TOKENIZER},
        "campaign_dataset_sha256": HASH,
        "run_identity": {"run_id": run_id}, **metadata,
    }), encoding="utf-8")


def fake_latest(directory, *, purpose, return_details):
    steps = [int(path.stem.removeprefix("meta_")) for path in directory.glob("meta_*.json")]
    return max(steps), []


def test_fresh_run_ids_are_unique_and_resume_is_frozen(tmp_path):
    left = make_campaign(tmp_path / "left")
    right = make_campaign(tmp_path / "right")
    assert left.manifest["run_id"] != right.manifest["run_id"]
    with left.locked(), pytest.raises(CampaignError, match="conflicts"):
        left.open(mode="fresh", model_tag="d1", base_steps=2, sft_steps=2,
                  settings_sha256=HASH, dataset_sha256=HASH,
                  tokenizer_sha256=TOKENIZER)
    with left.locked(), pytest.raises(CampaignError, match="settings_sha256"):
        left.open(mode="resume", model_tag="d1", base_steps=2, sft_steps=2,
                  settings_sha256="c" * 64, dataset_sha256=HASH,
                  tokenizer_sha256=TOKENIZER)
    with left.locked(), pytest.raises(CampaignError, match="quality policy"):
        left.open(mode="resume", model_tag="d1", base_steps=2, sft_steps=2,
                  settings_sha256=HASH, dataset_sha256=HASH,
                  tokenizer_sha256=TOKENIZER,
                  quality_policy={"version": 1, "suite_sha256": HASH,
                                  "protocol_sha256": HASH, "min_items": 1,
                                  "min_accuracy": 0.5})
    frozen = Campaign(tmp_path / "source-frozen")
    with frozen.locked():
        frozen.open(mode="fresh", model_tag="d1", base_steps=2, sft_steps=2,
                    settings_sha256=HASH, dataset_sha256=HASH,
                    tokenizer_sha256=TOKENIZER, source_sha256=HASH)
    with frozen.locked(), pytest.raises(CampaignError, match="source_sha256"):
        frozen.open(mode="resume", model_tag="d1", base_steps=2, sft_steps=2,
                    settings_sha256=HASH, dataset_sha256=HASH,
                    tokenizer_sha256=TOKENIZER, source_sha256="c" * 64)


@pytest.mark.parametrize("minimum_accuracy, expected", [
    (None, None), (0.0, True), (0.5, False),
])
def test_resume_routes_every_stage_and_acceptance_binds_reports(
        tmp_path, monkeypatch, minimum_accuracy, expected):
    monkeypatch.setattr(campaign_module, "find_last_step", fake_latest)
    monkeypatch.setattr(campaign_module, "load_checkpoint_with_tokenizer",
                        lambda *args, **kwargs: (None, {"state": 1}, {
                            "tokenizer": {"sha256": TOKENIZER},
                            "checkpoint_file_integrity": "sha256_model_and_optimizer",
                            "checkpoint_format_version": 2, "optimizer_ranks": [0],
                            "dataloader": {"states": [{}]},
                            "loop_state": {"torch_rng_states": [{"cpu": []}]},
                            "sft_resume": {"format_version": 3, "rng_lineage_verified": True,
                                           "rank_states": [{"rng": {}}]},
                        }, None))
    class FakeModel:
        config = SimpleNamespace(vocab_size=2)
        def eval(self):
            return self
        def __call__(self, *_args, **_kwargs):
            return torch.zeros((1, 1, 2))
    monkeypatch.setattr(campaign_module, "build_model",
                        lambda *args, **kwargs: (FakeModel(), SimpleNamespace(get_bos_token_id=lambda: 0), {}))
    policy_protocol = {"version": 1, "suite_sha256": HASH,
                       "tokenizer_sha256": TOKENIZER, "settings": {}}
    policy_hash = hashlib.sha256(json.dumps(
        policy_protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    policy = ({"version": 1, "suite_sha256": HASH,
               "protocol_sha256": policy_hash, "min_items": 1,
               "min_accuracy": minimum_accuracy} if minimum_accuracy is not None else None)
    campaign = make_campaign(tmp_path / "run", quality_policy=policy)
    run_id = campaign.manifest["run_id"]
    with campaign.locked():
        assert campaign.next_action() == ("base_train", None)
    write_checkpoint(campaign.root, "base", 1, run_id, "base1",
                     optimization_run={"status": "signal_stopped"})
    with campaign.locked():
        assert campaign.next_action() == ("base_train", 1)
    write_checkpoint(campaign.root, "base", 2, run_id, "base2",
                     optimization_run={"status": "complete"})
    with campaign.locked():
        assert campaign.next_action() == ("base_eval", 2)
        report = campaign.root / "base_report.json"
        report.write_text(json.dumps({
            "checkpoint": {"checkpoint_id": "base2", "run_identity": {"run_id": run_id}},
            "overall": {"bpb": 1.0, "scored_bytes": 10, "target_count": 2, "sample_count": 1},
            "evaluation": {"split": "test", "steps": 1, "tokenizer_sha256": TOKENIZER,
                           "data_fingerprint_sha256": HASH},
        }), encoding="utf-8")
        campaign.record_evaluation("base_eval", report)
        assert campaign.next_action() == ("chat_sft", None)
    write_checkpoint(campaign.root, "sft", 1, run_id, "sft1",
                     source_checkpoint_id="base2", sft_resume={"early_stop_state": {"stopped": False}})
    with campaign.locked():
        assert campaign.next_action() == ("chat_sft", 1)
    write_checkpoint(campaign.root, "sft", 2, run_id, "sft2",
                     source_checkpoint_id="sft1", sft_resume={"early_stop_state": {"stopped": False}})
    with campaign.locked():
        assert campaign.next_action() == ("sft_eval", 2)
        report = campaign.root / "sft_report.json"
        protocol = {"version": 1, "suite_sha256": HASH,
                    "tokenizer_sha256": TOKENIZER, "settings": {}}
        protocol["protocol_sha256"] = hashlib.sha256(json.dumps(
            protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        report.write_text(json.dumps({
            "model": {"checkpoint_id": "sft2", "run_identity": {"run_id": run_id}},
            "protocol": protocol, "overall": {"total": 1, "accuracy": 0.0},
            "items": [{"id": "one"}], "generation": {"coverage": {"completed": 1, "expected": 1}},
        }), encoding="utf-8")
        campaign.record_evaluation("sft_eval", report)
        assert campaign.next_action() == ("accept", None)
        accepted = campaign.accept()
        assert accepted["experiment_completed"] and accepted["resumable"]
        assert accepted["quality_passed"] is expected
        assert campaign.next_action() == ("done", None)
        assert campaign.accept() == accepted
    report.write_text("{}", encoding="utf-8")
    with campaign.locked(), pytest.raises(CampaignError, match="changed"):
        campaign.next_action()


def test_ambiguous_resume_requires_an_explicit_run(tmp_path):
    with pytest.raises(CampaignError, match="found 0"):
        choose_resumable(tmp_path)
    first = make_campaign(tmp_path / "one")
    assert choose_resumable(tmp_path) == first.root
    second = make_campaign(tmp_path / "two")
    with pytest.raises(CampaignError, match="found 2"):
        choose_resumable(tmp_path)
    assert choose_resumable(tmp_path, second.manifest["run_id"]) == second.root
