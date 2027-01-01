"""Cross-stage campaign GPU accounting and interrupted evaluation recovery."""

import json
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

import nanochat.campaign as campaign_module
from nanochat.checkpoint_execution import EXECUTION_VERSION_FIELD, TRAINING_EXECUTION_VERSION
from nanochat.checkpoint_manager import CHECKPOINT_FORMAT_VERSION
from nanochat.model_config import GPTConfig, bind_model_config
from nanochat.chat_protocol import SFT_RESUME_VERSION
from nanochat.campaign import Campaign, CampaignError
from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
import scripts.campaign as campaign_script
from scripts.campaign import _run_charged
from test_campaign import mock_release, sft_quality_fixture


HASH = "a" * 64
TOKENIZER = "b" * 64
BASE_ID = "b" * 32


def _boundary(step):
    """Metadata for the real reader. Only shard discovery is stubbed here."""
    return {
        **bind_model_config(GPTConfig()),
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION,
        "step": step, "optimizer_ranks": [0],
        "checkpoint_manifest": {"version": 2, "files": [
            {"path": name, "size": 1, "sha256": HASH}
            for name in (f"model_{step:06d}.pt", f"optim_{step:06d}_rank0.pt")
        ]},
    }


def _campaign(tmp_path, monkeypatch, *, cap=600.0, used=100.0, sidecar=None):
    def fake_latest(directory, **_kwargs):
        steps = [int(path.stem.removeprefix("meta_"))
                 for path in directory.glob("meta_*.json")]
        return max(steps), []
    monkeypatch.setattr(campaign_module, "find_last_step", fake_latest)
    monkeypatch.setattr(campaign_module, "require_completed_checkpoint", mock_release)
    campaign = Campaign(tmp_path / "run")
    with campaign.locked():
        campaign.open(mode="fresh", model_tag="d1", base_steps=2, sft_steps=2,
                      settings_sha256=HASH, dataset_sha256=HASH,
                      tokenizer_sha256=TOKENIZER,
                      gpu_budget_hours=cap / 3600 if cap is not None else None)
    folder = campaign.root / "base_checkpoints" / "d1"
    folder.mkdir(parents=True)
    metadata = {
        **_boundary(2), "checkpoint_id": BASE_ID,
        "tokenizer": {"sha256": TOKENIZER}, "campaign_dataset_sha256": HASH,
        "run_identity": {"run_id": campaign.manifest["run_id"]},
        "optimization_run": {"status": "complete", "budget": (
            {"total_gpu_seconds": cap, "used_gpu_seconds": used} if cap is not None else None)},
    }
    (folder / "meta_000002.json").write_text(json.dumps(metadata), encoding="utf-8")
    if sidecar is not None:
        (folder / "budget_ledger.json").write_text(json.dumps({
            "total_gpu_seconds": cap, "used_gpu_seconds": sidecar,
        }), encoding="utf-8")
    return campaign


def _record_base_report(campaign):
    report = campaign.root / "base_report.json"
    report.write_text(json.dumps({
        "checkpoint": {"checkpoint_id": BASE_ID,
                       "run_identity": {"run_id": campaign.manifest["run_id"]}},
        "overall": {"bpb": 1.0, "scored_bytes": 10, "target_count": 2,
                    "sample_count": 1},
        "evaluation": {"split": "test", "steps": 1,
                       "tokenizer_sha256": TOKENIZER,
                       "data_fingerprint_sha256": HASH},
    }), encoding="utf-8")
    campaign.record_evaluation("base_eval", report)


def test_failed_and_interrupted_attempts_are_charged_once_before_sft(tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    campaign = _campaign(tmp_path, monkeypatch, sidecar=120.0)
    with campaign.locked():
        campaign.load()
        failed, limit = campaign.start_external_evaluation("base_eval", gpu_count=2)
        assert limit == pytest.approx(239.0)
        clock[0] += 3_000_000_000
        campaign.finish_external_evaluation(failed, succeeded=False)
        campaign.finish_external_evaluation(failed, succeeded=False)
        interrupted, _ = campaign.start_external_evaluation("base_eval", gpu_count=2)
    clock[0] += 5_000_000_000
    recovered = Campaign(campaign.root)
    with recovered.locked():
        recovered.load()
        assert recovered.next_action() == ("base_eval", 2)
        assert recovered.manifest["external_evaluations"][1]["status"] == "interrupted"
        succeeded, _ = recovered.start_external_evaluation("base_eval", gpu_count=2)
        clock[0] += 2_000_000_000
        recovered.finish_external_evaluation(succeeded, succeeded=True)
        _record_base_report(recovered)
        assert recovered.spent_gpu_hours_for_sft(minimum_gpu_seconds=0) == pytest.approx(140 / 3600)
        assert [item["gpu_seconds"] for item in recovered.manifest["external_evaluations"]] == [6, 10, 4]


def test_cap_prevents_another_evaluation_and_sft_preflight(tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    campaign = _campaign(tmp_path, monkeypatch, cap=126.0, used=120.0)
    with campaign.locked():
        campaign.load()
        attempt, limit = campaign.start_external_evaluation("base_eval", gpu_count=2)
        assert limit == pytest.approx(2.0)
        clock[0] += 3_000_000_000
        campaign.finish_external_evaluation(attempt, succeeded=True)
        with pytest.raises(CampaignError, match="no remaining GPU budget"):
            campaign.start_external_evaluation("base_eval", gpu_count=2)
        _record_base_report(campaign)
        with pytest.raises(CampaignError, match="insufficient campaign GPU budget"):
            campaign.spent_gpu_hours_for_sft()


def test_sft_evaluation_does_not_double_charge_base_and_catches_late_base_charge(
        tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    campaign = _campaign(tmp_path, monkeypatch, cap=500.0, used=100.0)
    with campaign.locked():
        campaign.load()
        base_attempt, _ = campaign.start_external_evaluation("base_eval")
        clock[0] += 2_000_000_000
        campaign.finish_external_evaluation(base_attempt, succeeded=True)
        _record_base_report(campaign)
        assert campaign.spent_gpu_hours_for_sft(minimum_gpu_seconds=0) == pytest.approx(102 / 3600)
        sft_training, _, spent = campaign.start_sft_training()
        assert spent == pytest.approx(102 / 3600)
        clock[0] += 1_000_000_000
        campaign.finish_external_evaluation(sft_training, succeeded=True)
    folder = campaign.root / "chatsft_checkpoints" / "d1"
    folder.mkdir(parents=True)
    quality_meta, report = sft_quality_fixture(2, "2" * 32)
    quality_meta["chat_protocol"] = chat_protocol_record()
    quality_meta["sft_resume"].update(format_version=SFT_RESUME_VERSION,
                                       chat_binding=chat_resume_binding(TOKENIZER))
    (folder / "meta_000002.json").write_text(json.dumps({
        **_boundary(2), "checkpoint_id": "2" * 32, "source_checkpoint_id": BASE_ID,
        "tokenizer": {"sha256": TOKENIZER}, "campaign_dataset_sha256": HASH,
        "run_identity": {"run_id": campaign.manifest["run_id"]},
        "sft_budget": {"total_gpu_seconds": 500, "used_gpu_seconds": 200},
        **quality_meta,
    }), encoding="utf-8")
    (folder / "sft_eval_000002.json").write_text(json.dumps(report), encoding="utf-8")
    (folder / "labels.json").write_text(json.dumps({"final": {"step": 2, "checkpoint_id": "2" * 32}}),
                                        encoding="utf-8")
    with campaign.locked():
        campaign.load()
        sft_attempt, limit = campaign.start_external_evaluation("sft_eval")
        assert limit == pytest.approx(299.0)
        clock[0] += 3_000_000_000
        campaign.finish_external_evaluation(sft_attempt, succeeded=True)
        late_base, _ = campaign.start_external_evaluation("base_eval")
        clock[0] += 4_000_000_000
        campaign.finish_external_evaluation(late_base, succeeded=False)
        _, limit = campaign.start_external_evaluation("sft_eval")
        assert limit == pytest.approx(292.0)


def test_sft_failure_before_first_checkpoint_is_carried_into_retry_and_resume(
        tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    campaign = _campaign(tmp_path, monkeypatch, cap=1000.0, used=100.0)
    with campaign.locked():
        campaign.load()
        base_attempt, _ = campaign.start_external_evaluation("base_eval")
        clock[0] += 2_000_000_000
        campaign.finish_external_evaluation(base_attempt, succeeded=True)
        _record_base_report(campaign)
        first, _, spent = campaign.start_sft_training()
        assert spent == pytest.approx(102 / 3600)
    clock[0] += 5_000_000_000
    recovered = Campaign(campaign.root)
    with recovered.locked():
        recovered.load()
        assert recovered.next_action() == ("chat_sft", None)
        assert recovered.manifest["sft_training_attempts"][0]["status"] == "interrupted"
        second, _, spent = recovered.start_sft_training()
        assert spent == pytest.approx(107 / 3600)
        clock[0] += 4_000_000_000
        recovered.finish_external_evaluation(second, succeeded=False)
    folder = campaign.root / "chatsft_checkpoints" / "d1"
    folder.mkdir(parents=True)
    (folder / "meta_000001.json").write_text(json.dumps({
        **_boundary(1), "checkpoint_id": "1" * 32, "source_checkpoint_id": BASE_ID,
        "tokenizer": {"sha256": TOKENIZER}, "campaign_dataset_sha256": HASH,
        "run_identity": {"run_id": campaign.manifest["run_id"]},
        "chat_protocol": chat_protocol_record(),
        "sft_resume": {"format_version": SFT_RESUME_VERSION, "chat_binding": chat_resume_binding(TOKENIZER)},
        "sft_budget": {"total_gpu_seconds": 1000, "used_gpu_seconds": 110},
    }), encoding="utf-8")
    with recovered.locked():
        recovered.load()
        assert recovered.next_action() == ("chat_sft", 1)
        third, _, spent = recovered.start_sft_training()
        # 102 + 5 + 4 = 111; the checkpoint's 110 seconds overlap that history.
        assert spent == pytest.approx(111 / 3600)
        recovered.finish_external_evaluation(third, succeeded=False)


def test_base_failure_before_first_checkpoint_is_charged_on_retry(tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    monkeypatch.setattr(campaign_module, "find_last_step",
                        lambda *_args, **_kwargs: (2, []))
    monkeypatch.setattr(campaign_module, "require_completed_checkpoint", mock_release)
    campaign = Campaign(tmp_path / "run")
    with campaign.locked():
        campaign.open(mode="fresh", model_tag="d1", base_steps=2, sft_steps=2,
                      settings_sha256=HASH, dataset_sha256=HASH,
                      tokenizer_sha256=TOKENIZER, gpu_budget_hours=1000 / 3600)
        first, _, spent = campaign.start_base_training()
        assert spent == 0
    clock[0] += 5_000_000_000
    recovered = Campaign(campaign.root)
    with recovered.locked():
        recovered.load()
        assert recovered.next_action() == ("base_train", None)
        second, _, spent = recovered.start_base_training()
        assert spent == pytest.approx(5 / 3600)
        clock[0] += 2_000_000_000
        recovered.finish_external_evaluation(second, succeeded=False)
    folder = campaign.root / "base_checkpoints" / "d1"
    folder.mkdir(parents=True)
    (folder / "meta_000002.json").write_text(json.dumps({
        **_boundary(2), "checkpoint_id": BASE_ID, "tokenizer": {"sha256": TOKENIZER},
        "campaign_dataset_sha256": HASH,
        "run_identity": {"run_id": campaign.manifest["run_id"]},
        "optimization_run": {"status": "complete", "budget": {
            "total_gpu_seconds": 1000, "used_gpu_seconds": 6,
        }},
    }), encoding="utf-8")
    with recovered.locked():
        recovered.load()
        assert recovered.next_action() == ("base_eval", 2)
        _, limit = recovered.start_external_evaluation("base_eval")
        assert limit == pytest.approx(992.0)


def test_command_wrapper_charges_a_failing_process(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=None)
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "import sys; sys.exit(7)"])
    assert _run_charged(args) == 7
    with campaign.locked():
        campaign.load()
        attempt = campaign.manifest["external_evaluations"][0]
        assert attempt["status"] == "failed"
        assert attempt["gpu_seconds"] >= 0


def test_command_wrapper_forwards_stop_before_killing_child(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=None)
    sent = []

    class Child:
        pid = 987654
        done = False

        def poll(self):
            return 0 if self.done else None

        def wait(self, timeout=None):
            if not sent:
                raise campaign_script._ChargedSignal(signal.SIGTERM)
            self.done = True
            return 0

    child = Child()
    monkeypatch.setattr(campaign_script.subprocess, "Popen", lambda *_args, **_kwargs: child)
    monkeypatch.setattr(campaign_script.os, "killpg", lambda pid, signum: sent.append((pid, signum)))
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "pass"])

    assert _run_charged(args) == 128 + signal.SIGTERM
    assert sent == [(child.pid, signal.SIGTERM)]
    assert child.done
    with campaign.locked():
        campaign.load()
        assert campaign.manifest["external_evaluations"][0]["status"] == "failed"


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="requires POSIX hangup")
def test_command_wrapper_translates_hangup_and_settles_ledger(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=None)
    previous = signal.getsignal(signal.SIGHUP)
    sent = []

    class Child:
        pid = 987654
        done = False

        def poll(self):
            return 0 if self.done else None

        def wait(self, timeout=None):
            if not sent:
                signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
            self.done = True
            return 0

    child = Child()
    monkeypatch.setattr(campaign_script.subprocess, "Popen", lambda *_args, **_kwargs: child)
    monkeypatch.setattr(campaign_script.os, "killpg", lambda pid, signum: sent.append((pid, signum)))
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "pass"])
    assert _run_charged(args) == 128 + signal.SIGHUP
    assert sent == [(child.pid, signal.SIGTERM)]
    assert child.done
    assert signal.getsignal(signal.SIGHUP) == previous
    assert campaign.load()["external_evaluations"][0]["status"] == "failed"


@pytest.mark.parametrize("interrupt_at", ["spawn", "register"])
def test_command_wrapper_forwards_stop_during_startup(tmp_path, monkeypatch, interrupt_at):
    campaign = _campaign(tmp_path, monkeypatch, cap=None)
    sent = []

    class Child:
        pid = 987654
        done = False

        def poll(self):
            return 0 if self.done else None

        def wait(self, timeout=None):
            assert sent == [(self.pid, signal.SIGTERM)]
            self.done = True
            return 0

    child = Child()

    def interrupt():
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    def spawn(*_args, **_kwargs):
        if interrupt_at == "spawn":
            interrupt()
        return child

    monkeypatch.setattr(campaign_script.subprocess, "Popen", spawn)
    monkeypatch.setattr(campaign_script.os, "killpg", lambda pid, signum: sent.append((pid, signum)))
    if interrupt_at == "register":
        monkeypatch.setattr(Campaign, "set_attempt_child_pid", lambda *_args: interrupt())
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "pass"])

    assert _run_charged(args) == 128 + signal.SIGTERM
    assert child.done
    with campaign.locked():
        campaign.load()
        assert campaign.manifest["external_evaluations"][0]["status"] == "failed"


def test_second_signal_does_not_interrupt_child_cleanup(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=1.2, used=0.0)
    killed = []

    class Child:
        pid = 987654
        done = False

        def poll(self):
            return 0 if self.done else None

        def wait(self, timeout=None):
            if not killed:
                raise subprocess.TimeoutExpired("child", timeout)
            self.done = True
            return 0

    child = Child()

    def killpg(pid, signum):
        killed.append((pid, signum))
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr(campaign_script.subprocess, "Popen", lambda *_args, **_kwargs: child)
    monkeypatch.setattr(campaign_script.os, "killpg", killpg)
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "pass"])

    assert _run_charged(args) == 124
    assert killed == [(child.pid, signal.SIGKILL)]
    assert child.done
    with campaign.locked():
        campaign.load()
        assert campaign.manifest["external_evaluations"][0]["status"] == "failed"


def test_sft_wrapper_injects_cumulative_spend(tmp_path, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(campaign_module.time, "monotonic_ns", lambda: clock[0])
    campaign = _campaign(tmp_path, monkeypatch, cap=1000.0, used=100.0)
    with campaign.locked():
        campaign.load()
        base_attempt, _ = campaign.start_external_evaluation("base_eval")
        clock[0] += 2_000_000_000
        campaign.finish_external_evaluation(base_attempt, succeeded=True)
        _record_base_report(campaign)
    output = tmp_path / "spent.txt"
    args = SimpleNamespace(run_dir=campaign.root, stage="sft", gpus=1, program=[
        sys.executable, "-c",
        "import pathlib,sys;pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
        str(output),
    ])
    assert _run_charged(args) == 0
    assert output.read_text().startswith("--budget-spent-gpu-hours=")
    assert float(output.read_text().split("=", 1)[1]) == pytest.approx(102 / 3600)
    with campaign.locked():
        campaign.load()
        assert campaign.manifest["sft_training_attempts"][0]["status"] == "completed"


def test_evaluation_wrapper_times_out_at_budget_deadline(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=1.2, used=0.0)
    args = SimpleNamespace(run_dir=campaign.root, stage="base_eval", gpus=1,
                           program=[sys.executable, "-c", "import time;time.sleep(10)"])
    assert _run_charged(args) == 124
    with campaign.locked():
        campaign.load()
        attempt = campaign.manifest["external_evaluations"][0]
        assert attempt["status"] == "failed"
        assert attempt["gpu_seconds"] > 0


def test_acceptance_rechecks_budget_and_rejects_live_attempts(tmp_path, monkeypatch):
    campaign = Campaign(tmp_path / "run")
    with campaign.locked():
        campaign.open(mode="fresh", model_tag="d1", base_steps=2, sft_steps=2,
                      settings_sha256=HASH, dataset_sha256=HASH,
                      tokenizer_sha256=TOKENIZER)
        for stage in campaign.manifest["stages"].values():
            stage["status"] = "completed"
        reports = {stage: {"path": f"{stage}.json", "sha256": HASH}
                   for stage in ("base_eval", "sft_eval")}
        for name, report in reports.items():
            campaign.manifest["stages"][name]["report"] = report
        monkeypatch.setattr(campaign, "reconcile", lambda: (
            {"checkpoint_id": "base2"}, {"checkpoint_id": "sft2", "step": 2, "metadata": {
                "tokenizer": {"sha256": TOKENIZER}, "chat_protocol": chat_protocol_record(),
                "sft_resume": {"format_version": 3, "chat_binding": chat_resume_binding(TOKENIZER)},
            }},
        ))
        spent = [50.0]
        monkeypatch.setattr(campaign, "_evaluation_budget", lambda *_args: (100.0, spent[0]))
        accepted = {
            "run_id": campaign.manifest["run_id"],
            "acceptance_gate_version": campaign_module.ACCEPTANCE_GATE_VERSION,
            "quality_policy_sha256": campaign.manifest.get("quality_policy_sha256"),
            "checkpoints": {"base": {"checkpoint_id": "base2"},
                            "sft": {"checkpoint_id": "sft2"}},
            "evaluation_reports": reports,
            "gpu_budget": {"total_gpu_seconds": 100.0,
                           "charged_gpu_seconds": 50.0,
                           "remaining_gpu_seconds": 50.0},
            "resumable": True, "inferable": True, "quality_passed": None,
        }
        (campaign.root / "acceptance.json").write_text(json.dumps(accepted), encoding="utf-8")
        assert campaign.next_action() == ("done", None)
        spent[0] = 60.0
        assert campaign.next_action() == ("accept", None)
        spent[0] = 101.0
        with pytest.raises(CampaignError, match="budget was exceeded"):
            campaign.next_action()
        campaign.manifest["external_evaluations"].append({"status": "running"})
        with pytest.raises(CampaignError, match="attempt is still running"):
            campaign.accept()


def test_orphaned_child_blocks_recovery_until_it_exits(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, monkeypatch, cap=1000.0, used=100.0)
    child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(10)"])
    try:
        with campaign.locked():
            campaign.load()
            attempt, _ = campaign.start_external_evaluation("base_eval")
            campaign.set_attempt_child_pid(attempt, child.pid)
            assert campaign.next_action() == ("base_eval", 2)
            assert campaign.manifest["external_evaluations"][0]["status"] == "running"
            with pytest.raises(CampaignError, match="still running"):
                campaign.finish_external_evaluation(attempt, succeeded=True)
            with pytest.raises(CampaignError, match="another GPU attempt"):
                campaign.start_external_evaluation("base_eval")
    finally:
        child.terminate()
        child.wait(timeout=5)
    with campaign.locked():
        campaign.load()
        assert campaign.next_action() == ("base_eval", 2)
        assert campaign.manifest["external_evaluations"][0]["status"] == "interrupted"
