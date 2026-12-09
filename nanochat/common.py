"""
Common utilities for nanochat.
"""

import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist

# The dtype used for compute (matmuls, activations). Master weights stay fp32 for optimizer precision.
# Linear layers cast their weights to this dtype in forward, replacing torch.amp.autocast.
# Override with NANOCHAT_DTYPE env var: "bfloat16", "float16", "float32"
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_DDP_ENV_VARS = ("RANK", "LOCAL_RANK", "WORLD_SIZE")


def _to_int_env(name, *, default=None):
    raw = os.environ.get(name)
    if raw is None:
        if default is not None:
            return default
        raise RuntimeError(f"Missing required environment variable {name}")
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def _resolve_compute_dtype_env():
    raw = os.environ.get("NANOCHAT_DTYPE")
    if raw is None:
        return None
    dtype = _DTYPE_MAP.get(raw.strip().lower())
    if dtype is None:
        allowed = ", ".join(sorted(_DTYPE_MAP.keys()))
        raise RuntimeError(f"NANOCHAT_DTYPE={raw!r} is unsupported. Allowed values: {allowed}")
    return dtype, raw.strip().lower()


def _detect_compute_dtype():
    override = _resolve_compute_dtype_env()
    if override is not None:
        dtype, _dtype_name = override
        return dtype
    if torch.cuda.is_available():
        local_rank_raw = os.environ.get("LOCAL_RANK")
        cuda_index = torch.cuda.current_device()
        if local_rank_raw is not None:
            try:
                cuda_index = int(local_rank_raw)
            except ValueError as exc:
                raise RuntimeError("LOCAL_RANK must be an integer for dtype detection") from exc
            if not 0 <= cuda_index < torch.cuda.device_count():
                raise RuntimeError(
                    f"LOCAL_RANK={cuda_index} is outside CUDA device count {torch.cuda.device_count()}"
                )
        # bf16 requires SM 80+ (Ampere: A100, A10, etc.)
        # Older GPUs like V100 (SM 70) and T4 (SM 75) only have fp16 tensor cores
        capability = torch.cuda.get_device_capability(cuda_index)
        if capability >= (8, 0):
            return torch.bfloat16
        # Keep the conservative fp32 default on pre-Ampere devices. Training
        # entrypoints with GradScaler support may explicitly opt into fp16 via
        # NANOCHAT_DTYPE=float16.
        return torch.float32
    # Note: MPS on recent macOS also handles bf16 fine, opt in via NANOCHAT_DTYPE=bfloat16
    return torch.float32


COMPUTE_DTYPE = _detect_compute_dtype()


def setup_default_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


logger = logging.getLogger(__name__)


def print0(s="", **kwargs):
    ddp_rank = _to_int_env("RANK", default=0)
    if ddp_rank == 0:
        print(s, **kwargs)


def is_ddp_requested() -> bool:
    """
    True if launched by torchrun (env present), even before init.
    Used to decide whether we *should* initialize a PG.
    """
    return all(k in os.environ for k in _DDP_ENV_VARS)


def is_ddp_initialized() -> bool:
    """
    True if torch.distributed is available and the process group is initialized.
    Used at cleanup to avoid destroying a non-existent PG.
    """
    return dist.is_available() and dist.is_initialized()


def get_dist_info():
    dist_keys = _DDP_ENV_VARS
    present = [key for key in dist_keys if key in os.environ]
    if present and len(present) != len(dist_keys):
        missing = [key for key in dist_keys if key not in os.environ]
        raise RuntimeError(
            "partial torchrun environment detected; refusing to silently run "
            f"single-process (present={present}, missing={missing})"
        )
    if is_ddp_requested():
        # We rely on torchrun's env to decide if we SHOULD init.
        # (Initialization itself happens in compute init.)
        try:
            ddp_rank = _to_int_env("RANK")
            ddp_local_rank = _to_int_env("LOCAL_RANK")
            ddp_world_size = _to_int_env("WORLD_SIZE")
        except RuntimeError as exc:
            raise RuntimeError("torchrun rank environment variables must be integers") from exc
        if ddp_world_size < 1:
            raise RuntimeError("WORLD_SIZE must be positive")
        if not 0 <= ddp_rank < ddp_world_size:
            raise RuntimeError(f"RANK must be in [0, WORLD_SIZE), got {ddp_rank}/{ddp_world_size}")
        if ddp_local_rank < 0:
            raise RuntimeError("LOCAL_RANK must be non-negative")
        return True, ddp_rank, ddp_local_rank, ddp_world_size
    return False, 0, 0, 1


def autodetect_device_type():
    # prefer to use CUDA if available, otherwise use MPS, otherwise fallback on CPU
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.backends.mps.is_available():
        device_type = "mps"
    else:
        device_type = "cpu"
    print0(f"Autodetected device type: {device_type}")
    return device_type


def compute_init(device_type="cuda", *, seed=42, allow_cpu_distributed=False):  # cuda|cpu|mps
    """Basic initialization that we keep doing over and over, so make common."""

    if device_type not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"unsupported device_type: {device_type!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device_type='cuda' requested but CUDA is unavailable")
    if device_type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device_type='mps' requested but MPS is unavailable")
    if (
        device_type != "cuda"
        and os.environ.get("NANOCHAT_DTYPE") is None
        and COMPUTE_DTYPE != torch.float32
    ):
        raise RuntimeError(
            f"compute dtype was auto-detected as {COMPUTE_DTYPE} from an available CUDA device, "
            f"but device_type={device_type!r} was requested. Restart with "
            "NANOCHAT_DTYPE=float32 (or an explicitly supported target dtype) so precision "
            "is resolved before importing model modules."
        )

    # Reproducibility
    # Note that we set the global seeds here, but most of the code uses explicit rng objects.
    # The only place where global rng might be used is nn.Module initialization of the model weights.
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if device_type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Precision
    if device_type == "cuda":
        torch.set_float32_matmul_precision(
            "high"
        )  # uses tf32 instead of fp32 for matmuls, see https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html

    # Distributed setup: CUDA/NCCL by default; CPU/Gloo is an explicit FSDP2 diagnostic opt-in.
    is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    if is_ddp_requested and device_type == "cpu" and allow_cpu_distributed:
        device = torch.device("cpu")
        dist.init_process_group(backend="gloo")
        dist.barrier()
    elif is_ddp_requested and device_type != "cuda":
        raise RuntimeError(
            f"torchrun/DDP was requested with device_type={device_type!r}, but nanochat only supports DDP on CUDA. "
            "Run without torchrun for CPU/MPS, or pass --device-type=cuda on a CUDA machine."
        )
    elif is_ddp_requested and device_type == "cuda":
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(device)  # make "cuda" default to this device
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    else:
        device = torch.device(device_type)  # mps|cpu

    if ddp_rank == 0:
        logger.info(f"Distributed world size: {ddp_world_size}")

    return is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size, device


def compute_cleanup():
    """Companion function to compute_init, to clean things up before script exit"""
    if is_ddp_initialized():
        dist.destroy_process_group()


def safe_torch_load(path, map_location=None, *, weights_only=True):
    """
    Load torch artifacts without enabling the executable pickle loader.

    PyTorch's default pickle loader can execute code embedded in untrusted files.
    The project pins a PyTorch version that supports ``weights_only=True``, so a
    compatibility fallback to the unrestricted loader would only weaken this
    contract.
    """
    if weights_only is not True:
        raise ValueError("safe_torch_load requires weights_only=True")
    return torch.load(path, map_location=map_location, weights_only=True)
