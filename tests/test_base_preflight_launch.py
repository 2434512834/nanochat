"""A formal Base launch must consume exactly one admitted compiled trial."""

import copy
import json
from dataclasses import asdict

import pytest

from nanochat.common import COMPUTE_DTYPE, compute_dtype_name
from scripts.base_preflight_launch import build_base_command, main
from scripts.optimization_experiments import main as experiments_main


def _devices():
    return [{"name": f"GPU {rank}", "capability": [8, 9],
             "total_memory_mib": 16000, "free_mib": 8000}
            for rank in range(2)]


@pytest.fixture
def report(tmp_path, monkeypatch):
    def fake_probe(config, *, batch_size, grad_accum_steps, attention_backend,
                   compile_model, model_seed, fp8, fp8_recipe,
                   optimizer, warmup_updates, steady_updates, world_size,
                   precision_policy=None, max_grad_norm=None, **_kwargs):
        rank_reports = [{
            "rank": rank, "local_rank": rank, "world_size": world_size,
            "status": "ok", "resolved_backend": "sdpa",
            "requested_backend": attention_backend,
            "effective_training_backend": "sdpa",
            "compute_dtype": str(COMPUTE_DTYPE), "fp8": fp8,
            "precision_policy": {**(precision_policy or {}), "device": f"cuda:{rank}"},
            "fp8_linear_count": 0, "finite_loss_grad_and_parameters": True,
            "successful_updates": warmup_updates + steady_updates,
            "batch_size": batch_size, "grad_accum_steps": grad_accum_steps,
            "max_grad_norm": max_grad_norm,
            "last_gradient_step": {"global_grad_norm": 2.0,
                                   "clip_coefficient": 0.625, "clipped": True},
            "gpu_name": f"GPU {rank}", "compute_capability": [8, 9],
            "total_memory_mib": 16000, "peak_reserved_mib": 1000,
        } for rank in range(world_size)]
        spec = {
            "model_config": asdict(config), "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "attention_backend": attention_backend,
            "compile_model": compile_model, "model_seed": model_seed,
            "fp8": fp8, "fp8_recipe": fp8_recipe,
            "independent_documents": False,
            "reset_document_positions": False,
            "optimizer": optimizer, "warmup_updates": warmup_updates,
            "steady_updates": steady_updates,
            "precision_policy": precision_policy,
            "max_grad_norm": max_grad_norm,
        }
        return {
            "status": "ok", "batch_size": batch_size,
            "requested_backend": attention_backend, "selected_backend": "sdpa",
            "effective_training_backend": "sdpa", "configuration": spec,
            "attempts": [{"status": "ok", "exit_code": 0,
                          "timed_out": False, "rank_reports": rank_reports}],
            "memory_margin": {"admitted": True, "required_reserve_mib": 2000},
        }

    monkeypatch.setattr("scripts.optimization_experiments.gpu_preflight", fake_probe)
    monkeypatch.setattr("scripts.optimization_experiments.torch.cuda.device_count", lambda: 2)
    # This fixture validates a saved two-GPU report without launching kernels.
    # Keep precision resolution deterministic when the CPU acceptance runner
    # hides CUDA devices from pytest.
    monkeypatch.setattr("nanochat.common.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("nanochat.common.torch.cuda.get_device_capability",
                        lambda _device=None: (8, 9))
    monkeypatch.setenv("NANOCHAT_DTYPE", compute_dtype_name(COMPUTE_DTYPE))
    path = tmp_path / "report.json"
    assert experiments_main([
        "--depth", "1", "--aspect-ratio", "128", "--head-dim", "64",
        "--vocab-size", "128", "--sequence-len", "8", "--attention", "mha",
        "--window-pattern", "L", "--gpu-preflight", "--device-batch-size", "4", "--attention-backend", "sdpa",
        "--max-grad-norm", "1.25",
        "--nproc-per-node", "2", "--output", str(path),
    ]) == 0
    return json.loads(path.read_text(encoding="utf-8"))


def test_segmented_preflight_cannot_launch_base(report):
    gpu = report[0]["gpu_preflight"]
    gpu["trials"][0]["configuration"]["independent_documents"] = True
    with pytest.raises(ValueError, match="Segmented preflight reports"):
        build_base_command(report, 0, [], compute_dtype=str(COMPUTE_DTYPE), devices=_devices())


def test_old_continuous_preflight_launches_without_retired_flag(report):
    gpu = report[0]["gpu_preflight"]
    args = [arg for arg in gpu["recommendation"]["base_cli_args"]
            if arg != "--no-independent-documents" and not arg.startswith("--fp32-matmul-mode=")]
    gpu["recommendation"]["base_cli_args"] = gpu["recommended_base_cli_args"] = args
    command = build_base_command(report, 0, [], compute_dtype=str(COMPUTE_DTYPE), devices=_devices())
    assert command.count("--no-independent-documents") == 1
    assert any(arg.startswith("--fp32-matmul-mode=") for arg in command)


def test_launch_pins_backend_batch_and_torchrun(report):
    command = build_base_command(
        report, 0, ["--dataset-path", "/data/train", "--eval-every=20"],
        compute_dtype=str(COMPUTE_DTYPE), devices=_devices(), python="python",
    )
    assert command[:8] == [
        "python", "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node=2", "--max_restarts=0", "-m", "scripts.base_train",
    ]
    assert "--device-batch-size=4" in command
    assert "--no-independent-documents" in command
    assert "--attention-backend=sdpa" in command
    assert "--max-grad-norm=1.25" in command
    assert "--total-batch-size=64" in command
    assert "--attention-backend=auto" not in command
    assert command[-3:] == ["--dataset-path", "/data/train", "--eval-every=20"]


@pytest.mark.parametrize("change", [
    lambda r: r[0]["gpu_preflight"]["trials"][0]["configuration"].update(compile_model=False),
    lambda r: r[0]["gpu_preflight"]["recommendation"].update(device_batch_size=8),
    lambda r: r[0]["gpu_preflight"]["recommendation"].update(attention_backend="fa3"),
    lambda r: r[0]["gpu_preflight"]["recommendation"].update(
        expected_model_config={"sequence_len": 16}),
    lambda r: r[0]["gpu_preflight"]["trials"][0]["configuration"].update(fp8=True),
    lambda r: r[0]["gpu_preflight"]["trials"][0]["configuration"].update(
        independent_documents=True),
    lambda r: r[0]["gpu_preflight"]["trials"][0]["configuration"].update(
        max_grad_norm=0.75),
])
def test_stale_or_mixed_recommendation_is_rejected(report, change):
    modified = copy.deepcopy(report)
    change(modified)
    with pytest.raises(ValueError):
        build_base_command(modified, 0, [], compute_dtype=str(COMPUTE_DTYPE),
                           devices=_devices())


@pytest.mark.parametrize("extra", [
    ["--device-batch-size", "8"], ["--attention-backend=auto"],
    ["--attention-b", "fa3"], ["--fp8"], ["--resume-from-step=4"],
    ["--no-independent-documents"], ["--train-profile-dir=/tmp/trace"],
    ["--max-grad-norm=100"],
    ["--ffn-hidden-dim", "256"], ["--ffn-activation=swiglu"], ["--ffn-h", "256"],
    ["--moe"], ["--experts=4"],
    ["--fa2-deterministic"], ["--cuda-graph=on"],
])
def test_extra_args_cannot_override_probed_configuration(report, extra):
    with pytest.raises(ValueError, match="override or bypass"):
        build_base_command(report, 0, extra, compute_dtype=str(COMPUTE_DTYPE),
                           devices=_devices())


def test_current_gpu_or_precision_mismatch_rejected(report):
    with pytest.raises(ValueError, match="precision"):
        build_base_command(report, 0, [], compute_dtype="torch.float16", devices=_devices())
    exhausted = _devices()
    exhausted[1]["free_mib"] = 1000
    with pytest.raises(ValueError, match="no longer has"):
        build_base_command(report, 0, [], compute_dtype=str(COMPUTE_DTYPE),
                           devices=exhausted)


def test_monitor_only_gradient_policy_is_launchable(report):
    modified = copy.deepcopy(report)
    gpu = modified[0]["gpu_preflight"]
    trial = gpu["trials"][0]
    trial["configuration"]["max_grad_norm"] = None
    for rank in trial["attempts"][-1]["rank_reports"]:
        rank["max_grad_norm"] = None
        rank["last_gradient_step"] = {
            "global_grad_norm": 2.0, "clip_coefficient": 1.0, "clipped": False,
        }
    args = [argument for argument in gpu["recommendation"]["base_cli_args"]
            if not argument.startswith("--max-grad-norm=")]
    gpu["recommendation"]["base_cli_args"] = args
    gpu["recommended_base_cli_args"] = args
    command = build_base_command(modified, 0, [], compute_dtype=str(COMPUTE_DTYPE),
                                 devices=_devices())
    assert not any(argument.startswith("--max-grad-norm=") for argument in command)


def test_gradient_clip_stats_must_match_trial(report):
    modified = copy.deepcopy(report)
    rank = modified[0]["gpu_preflight"]["trials"][0]["attempts"][-1]["rank_reports"][0]
    rank["last_gradient_step"]["clip_coefficient"] = 1.0
    with pytest.raises(ValueError, match="gradient clipping stats"):
        build_base_command(modified, 0, [], compute_dtype=str(COMPUTE_DTYPE),
                           devices=_devices())


def test_cli_can_validate_and_print_without_launch(report, tmp_path, monkeypatch, capsys):
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr("scripts.base_preflight_launch.current_cuda_devices", _devices)
    assert main(["--report", str(path), "--candidate-index", "0", "--print-command",
                 "--", "--eval-every=20"]) == 0
    assert "--attention-backend=sdpa" in capsys.readouterr().out


def test_cli_exports_canonical_runtime_model_config(report, tmp_path, monkeypatch):
    from nanochat.model_config import GPTConfig, bind_model_config

    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    expected = report[0]["gpu_preflight"]["recommendation"]["expected_model_config"]
    monkeypatch.setattr("scripts.base_preflight_launch.current_cuda_devices", _devices)

    def fake_launch(command, *, cwd, env):
        contract = json.loads(env["NANOCHAT_GPU_PREFLIGHT_CONTRACT"])
        assert contract == {
            "version": 1,
            "model_config": bind_model_config(GPTConfig(**expected))["model_config"],
            "backend": "sdpa",
            "world_size": 2,
        }
        assert contract["model_config"] != expected
        return 0

    monkeypatch.setattr("scripts.base_preflight_launch.subprocess.call", fake_launch)
    assert main(["--report", str(path), "--candidate-index", "0"]) == 0
