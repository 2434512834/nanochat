import json
import hashlib
from types import SimpleNamespace

import torch

import pytest

import nanochat.campaign as campaign_module
from nanochat.campaign import Campaign, CampaignError, choose_resumable
from nanochat.base_rng import capture_base_rng
from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from scripts.chat_sft_core import capture_training_rng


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


def sft_quality_fixture(step, checkpoint_id, data_fingerprint=HASH):
    metadata = {
        "sft_eval_protocol": {"version": 3, "validation_tasks": ["fixture"]},
        "sft_resume": {"data_fingerprint": data_fingerprint, "lr_total_steps": step,
                       "config": {"min_val_examples": 1, "min_val_targets": 2, "min_val_task_examples": 1}},
    }
    report = {"step": step, "checkpoint_id": checkpoint_id, "status": "complete", "chatcore": {}, "test": None,
              "evaluation_data_fingerprint": data_fingerprint,
              "validation": {"bpb": 1.0, "valid_targets": 2, "valid_bytes": 10,
                             "coverage_verified": True, "evaluated_examples": 1, "task_counts": {"fixture": 1},
                             "qualification": {"accepted": True}}}
    return metadata, report


def mock_release(directory, phase, step, metadata):
    if phase == "base":
        if metadata.get("optimization_run", {}).get("status") != "complete":
            raise ValueError("Base completion not yet reached")
        return
    labels = json.loads((directory / "labels.json").read_text())
    if labels.get("final") != {"step": step, "checkpoint_id": metadata["checkpoint_id"]}:
        raise ValueError("SFT did not publish its final checkpoint")


@pytest.mark.parametrize("dtype, scaler_state, expected", [
    ("bfloat16", None, True),
    ("torch.bfloat16", None, True),
    ("float16", None, False),
    ("torch.float16", None, False),
    ("float16", {}, False),
    ("bfloat16", {}, False),
])
def test_sft_resume_rejects_removed_precision_and_scaler(dtype, scaler_state, expected):
    rng = capture_training_rng("cpu")
    rng["torch_cuda"] = [0] * 16
    metadata = {
        "step": 2, "checkpoint_format_version": 2,
        "optimizer_ranks": [0],
        "precision_policy": {"device": "cuda", "compute_dtype": dtype},
        "sft_resume": {
            "format_version": 3, "rng_lineage_verified": True,
            "step": 2, "data_fingerprint": HASH, "config": {},
            "optimizer_groups": [], "scaler_state": scaler_state,
            "rank_states": [{
                "rank": 0, "rng": rng, "packer": {},
                "backward_counts": {}, "committed_counts": {},
                "task_target_counts": {}, "source_target_counts": {},
            }],
        },
    }
    assert campaign_module._has_exact_resume_state(metadata, "sft") is expected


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


@pytest.mark.parametrize("minimum_accuracy, expected, isolation_passed, all_unseen, reported_unseen", [
    (None, None, True, True, 1), (0.0, True, True, True, 1),
    (0.5, False, True, True, 1), (0.0, False, False, True, 1),
    (0.0, False, True, False, 0), (0.0, False, True, True, 0),
])
def test_resume_routes_every_stage_and_acceptance_binds_reports(
        tmp_path, monkeypatch, minimum_accuracy, expected, isolation_passed,
        all_unseen, reported_unseen):
    monkeypatch.setenv("NANOCHAT_DTYPE", "bfloat16")
    monkeypatch.setattr(campaign_module, "find_last_step", fake_latest)
    monkeypatch.setattr(campaign_module, "require_completed_checkpoint", mock_release)
    monkeypatch.setattr(campaign_module, "_read_metadata",
                        lambda directory, step: json.loads((directory / f"meta_{step:06d}.json").read_bytes()))
    def fake_checkpoint(_directory, step, *_args, **_kwargs):
        return None, {"state": 1}, {
            "step": step,
            "tokenizer": {"sha256": TOKENIZER},
            "checkpoint_file_integrity": "sha256_model_and_optimizer",
            "checkpoint_format_version": 2, "optimizer_ranks": [0],
            "precision_policy": {"device": "cpu", "compute_dtype": "float32"},
            "dataloader": {"states": [{"config": {}}]},
            "loop_state": {"rng_version": 2, "torch_rng_states": [capture_base_rng("cpu", 0)]},
            "sft_resume": {
                "format_version": 3, "rng_lineage_verified": True,
                "step": step, "data_fingerprint": HASH,
                "config": {}, "optimizer_groups": [],
                "rank_states": [{
                    "rank": 0, "rng": capture_training_rng("cpu"),
                    "packer": {}, "backward_counts": {}, "committed_counts": {},
                    "task_target_counts": {}, "source_target_counts": {},
                }],
            },
        }, None

    monkeypatch.setattr(campaign_module, "load_checkpoint_with_tokenizer", fake_checkpoint)
    class FakeModel:
        config = SimpleNamespace(vocab_size=2)
        def eval(self):
            return self
        def __call__(self, *_args, **_kwargs):
            return torch.zeros((1, 1, 2))
    def fake_build_model(*args, **kwargs):
        assert args[2] == torch.device("cpu") and args[3] == "eval"
        assert kwargs["attention_backend"] == "sdpa"
        assert kwargs["precision_policy"].dtype == torch.float32
        return FakeModel(), SimpleNamespace(get_bos_token_id=lambda: 0), {}

    monkeypatch.setattr(campaign_module, "build_model", fake_build_model)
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
    resume_state = {"early_stop_state": {"stopped": False}, "chat_binding": chat_resume_binding(TOKENIZER),
                    "data_fingerprint": HASH}
    write_checkpoint(campaign.root, "sft", 1, run_id, "sft1", source_checkpoint_id="base2",
                     chat_protocol=chat_protocol_record(), sft_resume=resume_state)
    with campaign.locked():
        assert campaign.next_action() == ("chat_sft", 1)
    quality_meta, internal_evidence = sft_quality_fixture(2, "sft2")
    quality_meta["sft_resume"].update(resume_state)
    write_checkpoint(campaign.root, "sft", 2, run_id, "sft2",
                     source_checkpoint_id="sft1", chat_protocol=chat_protocol_record(), **quality_meta)
    with campaign.locked():
        assert campaign.next_action() == ("chat_sft", 2)
        internal_report = campaign.root / "chatsft_checkpoints" / campaign.manifest["model_tag"] / "sft_eval_000002.json"
        internal_evidence["evaluation_data_fingerprint"] = TOKENIZER
        internal_report.write_text(json.dumps(internal_evidence), encoding="utf-8")
        assert campaign.next_action() == ("chat_sft", 2)
        internal_evidence["evaluation_data_fingerprint"] = HASH
        internal_report.write_text(json.dumps(internal_evidence), encoding="utf-8")
        assert campaign.next_action() == ("chat_sft", 2)
        failed = dict(internal_evidence, status="evaluation_failed", error="injected failure")
        internal_report.write_text(json.dumps(failed), encoding="utf-8")
        assert campaign.next_action() == ("chat_sft", 2)
        unqualified = dict(internal_evidence, status="evaluation_unqualified", validation={
            **internal_evidence["validation"], "valid_targets": 1,
            "qualification": {"accepted": False, "reason": "too_few_targets"},
        })
        internal_report.write_text(json.dumps(unqualified), encoding="utf-8")
        with pytest.raises(CampaignError, match="did not qualify: too_few_targets"):
            campaign.next_action()
        internal_report.write_text(json.dumps(internal_evidence), encoding="utf-8")
        (internal_report.parent / "labels.json").write_text(json.dumps({
            "final": {"step": 2, "checkpoint_id": "sft2"},
        }), encoding="utf-8")
        assert campaign.next_action() == ("sft_eval", 2)
        report = campaign.root / "sft_report.json"
        protocol = {"version": 1, "suite_sha256": HASH,
                    "tokenizer_sha256": TOKENIZER, "settings": {}}
        protocol_hash = hashlib.sha256(json.dumps(
            protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        run_hash = hashlib.sha256(json.dumps(
            {**protocol, "checkpoint_id": "sft2"}, ensure_ascii=False,
            sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        protocol.update(protocol_sha256=protocol_hash, run_sha256=run_hash,
                        checkpoint_id="sft2")
        report.write_text(json.dumps({
            "model": {"checkpoint_id": "sft2", "run_identity": {"run_id": run_id}},
            "protocol": protocol, "overall": {"total": 1, "correct": 0, "accuracy": 0.0},
            "items": [{"id": "one", "slice": "unseen" if all_unseen else "fixed",
                       "normalized_correct": False}],
            "generation": {"coverage": {"completed": 1, "expected": 1}},
            "exact_overlap": {"exact_overlap_checked": True,
                              "unseen_cases_checked": reported_unseen},
            "split_audits": [{"status": "pass", "group_audit_available": True,
                              "near_scope_complete": True, "report_sha256": HASH,
                              "source_manifest_sha256": HASH}],
            "split_isolation": {"all_audits_passed": isolation_passed,
                                "group_audit_complete": isolation_passed,
                                "audits_supplied": 1, "datasets": 1},
        }), encoding="utf-8")
        if minimum_accuracy is None:
            original_report = report.read_text(encoding="utf-8")
            wrong_identity = json.loads(original_report)
            wrong_identity["protocol"]["checkpoint_id"] = "different"
            report.write_text(json.dumps(wrong_identity), encoding="utf-8")
            with pytest.raises(CampaignError, match="valid protocol"):
                campaign.record_evaluation("sft_eval", report)
            wrong_score = json.loads(original_report)
            wrong_score["overall"]["accuracy"] = 1.0
            report.write_text(json.dumps(wrong_score), encoding="utf-8")
            with pytest.raises(CampaignError, match="valid protocol"):
                campaign.record_evaluation("sft_eval", report)
            report.write_text(original_report, encoding="utf-8")
        campaign.record_evaluation("sft_eval", report)
        assert campaign.next_action() == ("accept", None)
        accepted = campaign.accept()
        assert accepted["experiment_completed"] and accepted["resumable"]
        assert accepted["quality_passed"] is expected
        assert campaign.next_action() == (("accept", None) if expected is False else ("done", None))
        assert campaign.accept() == accepted
        acceptance_path = campaign.root / "acceptance.json"
        stale = {**accepted, "acceptance_gate_version": 1}
        acceptance_path.write_text(json.dumps(stale), encoding="utf-8")
        assert campaign.next_action() == ("accept", None)
        acceptance_path.write_text(json.dumps({**accepted, "quality_reason": "stale gate"}),
                                   encoding="utf-8")
        refreshed = campaign.accept()
        assert refreshed["acceptance_gate_version"] == 2
        assert refreshed["quality_passed"] is expected
        assert refreshed["quality_reason"] == accepted["quality_reason"]
    report.write_text("{}", encoding="utf-8")
    with campaign.locked(), pytest.raises(CampaignError, match="changed"):
        campaign.next_action()


def test_ambiguous_resume_requires_an_explicit_run(tmp_path):
    with pytest.raises(CampaignError, match="found 0"):
        choose_resumable(tmp_path)
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    (cycle / "run_manifest.json").write_text(json.dumps({"kind": "training_cycle", "schema_version": 1}))
    first = make_campaign(tmp_path / "one")
    assert choose_resumable(tmp_path) == first.root


def test_unbound_sft_route_rejects_both_resume_and_evaluation(tmp_path, monkeypatch):
    campaign = make_campaign(tmp_path / "run")
    stages = campaign.manifest["stages"]
    stages["base"]["status"] = stages["base_eval"]["status"] = "completed"
    stages["sft"]["status"] = "resumable"
    sft = {"step": 1, "metadata": {"tokenizer": {"sha256": TOKENIZER}, "sft_resume": {}}}
    monkeypatch.setattr(campaign, "reconcile", lambda: ({"step": 2}, sft))

    with pytest.raises(CampaignError, match="step 1.*incomplete chat protocol"):
        campaign.next_action()
    sft["metadata"]["chat_protocol"] = chat_protocol_record()
    sft["metadata"]["sft_resume"]["chat_binding"] = chat_resume_binding(HASH)
    with pytest.raises(CampaignError, match="step 1.*chat encoder"):
        campaign.next_action()

    del sft["metadata"]["chat_protocol"]
    del sft["metadata"]["sft_resume"]["chat_binding"]
    stages["sft"]["status"] = "completed"
    sft["step"] = 2
    with pytest.raises(CampaignError, match="step 2.*incomplete chat protocol"):
        campaign.next_action()
    sft["metadata"]["chat_protocol"] = chat_protocol_record()
    sft["metadata"]["sft_resume"]["chat_binding"] = chat_resume_binding(TOKENIZER)
    assert campaign.next_action() == ("sft_eval", 2)
    second = make_campaign(tmp_path / "two")
    with pytest.raises(CampaignError, match="found 2"):
        choose_resumable(tmp_path)
    assert choose_resumable(tmp_path, second.manifest["run_id"]) == second.root
