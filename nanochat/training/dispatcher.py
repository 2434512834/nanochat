"""Select a training runtime before initializing CUDA or a process group."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingLaunch:
    mode: str
    world_size: int
    rank: int
    local_rank: int


def resolve_training_mode(requested="auto", *, environ=None, device_type="cuda",
                          cuda_device_count=None, distributed_initialized=False,
                          cpu_distributed=False):
    environ = os.environ if environ is None else environ
    if requested not in ("auto", "single", "multi"):
        raise ValueError("training mode must be auto, single or multi")
    if device_type not in ("cuda", "cpu", "mps"):
        raise ValueError("device type must be cuda, cpu or mps")
    keys = ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    present = [key in environ for key in keys]
    if any(present) and not all(present):
        raise ValueError("distributed launch requires WORLD_SIZE, RANK and LOCAL_RANK together")
    if all(present):
        try:
            world, rank, local_rank = (int(environ[key]) for key in keys)
        except ValueError as error:
            raise ValueError("distributed rank and world size must be integers") from error
        if world < 1 or rank < 0 or rank >= world or local_rank < 0:
            raise ValueError("invalid distributed world size or rank")
        if "LOCAL_WORLD_SIZE" in environ:
            try:
                local_world = int(environ["LOCAL_WORLD_SIZE"])
            except ValueError as error:
                raise ValueError("LOCAL_WORLD_SIZE must be an integer") from error
            if local_world < 1 or local_rank >= local_world:
                raise ValueError("LOCAL_RANK exceeds LOCAL_WORLD_SIZE")
    else:
        world, rank, local_rank = 1, 0, 0
        if "LOCAL_WORLD_SIZE" in environ:
            raise ValueError("LOCAL_WORLD_SIZE requires a complete distributed launch")
    mode = ("multi" if world > 1 else "single") if requested == "auto" else requested
    if mode == "single" and (all(present) or distributed_initialized):
        raise ValueError("single mode requires a direct, non-distributed launch")
    if mode == "multi":
        if world <= 1 or not all(present):
            raise ValueError("multi mode requires a valid torchrun launch with WORLD_SIZE > 1")
        if device_type != "cuda" and not (device_type == "cpu" and cpu_distributed):
            raise ValueError("multi mode requires CUDA (or an explicitly enabled CPU expert-parallel run)")
    if device_type == "cuda" and cuda_device_count is not None:
        if cuda_device_count < 1 or local_rank >= cuda_device_count:
            raise ValueError("LOCAL_RANK does not select an available CUDA device")
    return TrainingLaunch(mode, world, rank, local_rank)


def create_engine(requested="auto", *, environ=None, device_type="cuda",
                  cuda_device_count=None, distributed_initialized=False,
                  cpu_distributed=False):
    launch = resolve_training_mode(
        requested, environ=environ, device_type=device_type,
        cuda_device_count=cuda_device_count,
        distributed_initialized=distributed_initialized,
        cpu_distributed=cpu_distributed,
    )
    if launch.mode == "single":
        from nanochat.engines.single_gpu.engine import SingleGPUEngine
        return SingleGPUEngine(launch, device_type)
    from nanochat.engines.multi_gpu.engine import MultiGPUEngine
    return MultiGPUEngine(launch, device_type, cpu_distributed=cpu_distributed)
