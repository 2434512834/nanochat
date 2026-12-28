"""Mode selection must fail before any process group or CUDA initialization."""

import pytest

from nanochat.training.dispatcher import create_engine, resolve_training_mode


def launch(world=2, rank=0, local_rank=0, local_world=2):
    return {"WORLD_SIZE": str(world), "RANK": str(rank),
            "LOCAL_RANK": str(local_rank), "LOCAL_WORLD_SIZE": str(local_world)}


def test_single_does_not_need_distributed_environment():
    engine = create_engine("auto", environ={}, device_type="cuda", cuda_device_count=1)
    assert engine.__class__.__name__ == "SingleGPUEngine"
    assert engine.launch.world_size == 1


def test_auto_selects_multi_only_for_valid_multi_process_launch():
    engine = create_engine("auto", environ=launch(), device_type="cuda", cuda_device_count=2)
    assert engine.__class__.__name__ == "MultiGPUEngine"
    assert engine.launch.local_rank == 0


@pytest.mark.parametrize("mode,environment", [
    ("multi", {}), ("multi", launch(world=1, local_world=1)),
    ("single", launch()), ("single", launch(world=1, local_world=1)),
])
def test_explicit_mode_never_falls_back(mode, environment):
    with pytest.raises(ValueError):
        resolve_training_mode(mode, environ=environment, device_type="cuda", cuda_device_count=2)


@pytest.mark.parametrize("environment", [
    {"WORLD_SIZE": "2"}, launch(rank=2), launch(local_rank=2),
    launch(world=0), {**launch(), "LOCAL_WORLD_SIZE": "bad"},
])
def test_invalid_launch_rejected(environment):
    with pytest.raises(ValueError):
        resolve_training_mode("auto", environ=environment, device_type="cuda", cuda_device_count=2)


def test_local_rank_must_have_a_cuda_device():
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        resolve_training_mode("multi", environ=launch(local_rank=1),
                              device_type="cuda", cuda_device_count=1)


def test_cpu_expert_parallel_compatibility_is_explicit():
    with pytest.raises(ValueError):
        resolve_training_mode("multi", environ=launch(), device_type="cpu")
    result = resolve_training_mode("multi", environ=launch(), device_type="cpu",
                                   cpu_distributed=True)
    assert result.mode == "multi"
