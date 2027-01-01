"""
Common utilities for nanochat.
"""

import os
import re
import logging
import urllib.request
import tempfile
import shutil
import errno
from dataclasses import dataclass
from nanochat.offline import configure_offline_environment, offline_enabled, require_local_resource
from nanochat.disk_preflight import check_free_space

configure_offline_environment()

import torch
import torch.distributed as dist
from filelock import FileLock

# The dtype used for compute (matmuls, activations). Master weights stay fp32 for optimizer precision.
# Linear layers cast their weights to this dtype in forward, replacing torch.amp.autocast.
# Override with NANOCHAT_DTYPE env var: "bfloat16", "float32"
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float32": torch.float32}
def _detect_compute_dtype():
    env = os.environ.get("NANOCHAT_DTYPE")
    if env == "auto":
        env = None
    if env is not None:
        if env not in _DTYPE_MAP:
            raise ValueError(f"Unknown NANOCHAT_DTYPE={env!r}; use bfloat16 or float32")
        return _DTYPE_MAP[env], f"set via NANOCHAT_DTYPE={env}"
    if torch.cuda.is_available():
        # bf16 requires SM 80+ (Ampere: A100, A10, etc.)
        capability = torch.cuda.get_device_capability()
        if capability >= (8, 0):
            return torch.bfloat16, f"auto-detected: CUDA SM {capability[0]}{capability[1]} (bf16 supported)"
        # Older CUDA devices use FP32 because BF16 is unavailable.
        return torch.float32, f"auto-detected: CUDA SM {capability[0]}{capability[1]} (pre-Ampere, bf16 not supported, using fp32)"
    # Note: MPS on recent macOS also handles bf16 fine, opt in via NANOCHAT_DTYPE=bfloat16
    return torch.float32, "auto-detected: no CUDA (CPU/MPS)"
COMPUTE_DTYPE, COMPUTE_DTYPE_REASON = _detect_compute_dtype()


def compute_dtype_from_name(name):
    try:
        return _DTYPE_MAP[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown compute dtype {name!r}; use bfloat16 or float32") from error


def compute_dtype_name(dtype):
    for name, value in _DTYPE_MAP.items():
        if dtype == value:
            return name
    raise ValueError(f"Unsupported compute dtype {dtype}")


@dataclass(frozen=True)
class PrecisionPolicy:
    """The resolved compute precision for one already-selected device."""

    device: torch.device
    dtype_name: str
    dtype: torch.dtype
    strict_fp32: bool
    tf32_enabled: bool
    reason: str

    @property
    def fp32_matmul_mode(self):
        return "tf32" if self.tf32_enabled else "strict"

    def as_dict(self):
        """A checkpoint/manifest-safe representation (no torch objects)."""
        return {
            "device": str(self.device),
            "compute_dtype": self.dtype_name,
            "strict_fp32": self.strict_fp32,
            "tf32_enabled": self.tf32_enabled,
            "fp32_matmul_mode": self.fp32_matmul_mode,
            "precision_policy_version": 2,
            "reason": self.reason,
        }


def portable_precision(policy):
    """Canonical stage contract, preserving the device family and CUDA SM."""
    device = policy["device"].split(":")[0]
    dtype = policy["compute_dtype"].removeprefix("torch.")
    mode = policy.get("fp32_matmul_mode", "tf32" if policy.get("tf32_enabled") else "strict")
    sm = policy.get("cuda_sm")
    if device == "cuda" and sm is None:
        match = re.search(r"\bSM (\d+)\.(\d+)\b", policy.get("reason", ""))
        if not match:
            raise ValueError("CUDA precision contract has no SM capability")
        sm = list(map(int, match.groups()))
    if (device not in ("cpu", "cuda", "mps")
            or dtype not in ("float32", "bfloat16")
            or any(type(policy.get(key)) is not bool for key in ("strict_fp32", "tf32_enabled"))
            or mode not in ("strict", "tf32")
            or (mode == "tf32") != policy["tf32_enabled"]
            or (device == "cuda" and (not isinstance(sm, list) or len(sm) != 2
                                     or any(type(part) is not int or part < 0 for part in sm)))):
        raise ValueError("Invalid stage precision contract")
    return {"device": device, "compute_dtype": dtype, "strict_fp32": policy["strict_fp32"],
            "tf32_enabled": policy["tf32_enabled"], "fp32_matmul_mode": mode,
            **({"cuda_sm": sm} if device == "cuda" else {})}


def saved_fp32_matmul_mode(policy):
    """Read the explicit mode or its equivalent flag in an older record."""
    enabled = policy.get("tf32_enabled")
    if "tf32_enabled" in policy and type(enabled) is not bool:
        raise ValueError("Saved TF32 flag must be boolean")
    if "fp32_matmul_mode" not in policy:
        if enabled is None:
            return None
        return "tf32" if enabled else "strict"
    mode = policy["fp32_matmul_mode"]
    if mode not in ("strict", "tf32") or (enabled is not None and (mode == "tf32") != enabled):
        raise ValueError("Saved FP32 matmul mode conflicts with the TF32 policy")
    return mode


def resolve_precision_policy(device, requested=None, *, strict_fp32=False, fp32_matmul_mode=None,
                             cpu_bf16=False):
    """Resolve dtype after the process has bound its actual CPU/MPS/CUDA device.

    ``requested`` takes precedence over NANOCHAT_DTYPE. ``None`` uses that
    environment variable if present, otherwise a device-specific default.
    The module-level COMPUTE_DTYPE remains for old callers only.
    """
    device = torch.device(device)
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Unsupported precision device: {device}")
    if requested is None:
        requested = os.environ.get("NANOCHAT_DTYPE", "auto")
    if requested not in (*_DTYPE_MAP, "auto"):
        raise ValueError(f"Unknown compute dtype {requested!r}; use auto, bfloat16, or float32")
    if strict_fp32 and requested not in ("auto", "float32"):
        raise ValueError("strict_fp32 conflicts with a reduced compute dtype")
    if fp32_matmul_mode not in (None, "strict", "tf32"):
        raise ValueError("fp32_matmul_mode must be strict or tf32")
    if strict_fp32 and fp32_matmul_mode == "tf32":
        raise ValueError("strict_fp32 conflicts with TF32 matmul mode")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device} is unavailable")
        capability = torch.cuda.get_device_capability(device)
        if requested == "auto":
            requested = "float32" if strict_fp32 or capability < (8, 0) else "bfloat16"
        if requested == "bfloat16" and capability < (8, 0):
            raise RuntimeError(f"CUDA {device} SM {capability[0]}.{capability[1]} does not support bfloat16")
        reason = f"CUDA {device} SM {capability[0]}.{capability[1]}"
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        if requested == "auto":
            requested = "float32"
        if requested == "bfloat16":
            raise RuntimeError("bfloat16 on MPS is not validated by this model")
        reason = "MPS"
    else:
        if requested == "auto":
            requested = "float32"
        if requested == "bfloat16" and cpu_bf16:
            from nanochat.cpu_profiles.runtime import admit_native_bf16

            admit_native_bf16()
        elif requested != "float32":
            raise RuntimeError(f"{requested} on CPU is not validated by this model")
        reason = "CPU"

    mode = fp32_matmul_mode or ("tf32" if device.type == "cuda" and requested == "bfloat16"
                                and not strict_fp32 else "strict")
    if mode == "tf32" and device.type != "cuda":
        raise RuntimeError("TF32 matmul mode requires CUDA")
    if mode == "tf32" and capability < (8, 0):
        raise RuntimeError(f"TF32 matmul mode requires CUDA SM 8.0 or newer, got SM {capability[0]}.{capability[1]}")
    tf32_enabled = mode == "tf32"
    return PrecisionPolicy(
        device=device, dtype_name=requested, dtype=_DTYPE_MAP[requested],
        strict_fp32=bool(strict_fp32),
        tf32_enabled=tf32_enabled,
        reason=f"{reason}; compute={requested}; TF32={'enabled' if tf32_enabled else 'disabled'}",
    )


def apply_precision_policy(policy):
    """Apply matmul policy after device binding and before model execution."""
    if not isinstance(policy, PrecisionPolicy):
        raise TypeError("policy must be a PrecisionPolicy")
    if not policy.tf32_enabled:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    expected = "high" if policy.tf32_enabled else "highest"
    if (torch.get_float32_matmul_precision() != expected
            or torch.backends.cuda.matmul.allow_tf32 != policy.tf32_enabled
            or torch.backends.cudnn.allow_tf32 != policy.tf32_enabled):
        raise RuntimeError("PyTorch FP32 matmul backend did not apply the resolved precision policy")
    return policy


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors to log messages."""
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'
    def format(self, record):
        # Add color to the level name
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"
        # Format the message
        message = super().format(record)
        # Add color to specific parts of the message
        if levelname == 'INFO':
            # Highlight numbers and percentages
            message = re.sub(r'(\d+\.?\d*\s*(?:GB|MB|%|docs))', rf'{self.BOLD}\1{self.RESET}', message)
            message = re.sub(r'(Shard \d+)', rf'{self.COLORS["INFO"]}{self.BOLD}\1{self.RESET}', message)
        return message

def setup_default_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler]
    )

setup_default_logging()
logger = logging.getLogger(__name__)

def get_base_dir():
    # co-locate nanochat intermediates with other cached data in ~/.cache (by default)
    if os.environ.get("NANOCHAT_BASE_DIR"):
        nanochat_dir = os.environ.get("NANOCHAT_BASE_DIR")
    else:
        home_dir = os.path.expanduser("~")
        cache_dir = os.path.join(home_dir, ".cache")
        nanochat_dir = os.path.join(cache_dir, "nanochat")
    os.makedirs(nanochat_dir, exist_ok=True)
    return nanochat_dir

def download_file_with_lock(url, filename, postprocess_fn=None):
    """
    Downloads a file from a URL to a local path in the base directory.
    Uses a lock file to prevent concurrent downloads among multiple ranks.
    """
    base_dir = get_base_dir()
    file_path = os.path.join(base_dir, filename)
    lock_path = file_path + ".lock"

    if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
        return file_path

    if offline_enabled():
        require_local_resource(file_path, description=f"Cached download {filename}")
        raise FileNotFoundError(f"Cached download {filename} at {file_path} is empty; NANOCHAT_OFFLINE=1")

    with FileLock(lock_path):
        # Only a single rank can acquire this lock
        # All other ranks block until it is released

        # Recheck after acquiring lock
        if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
            return file_path

        # Publish only after the complete response is on the output filesystem.
        print(f"Downloading {url}...")
        staged_path = None
        try:
            with urllib.request.urlopen(url) as response:
                raw_size = response.headers.get("Content-Length")
                estimated = int(raw_size) if raw_size and raw_size.isdecimal() else 0
                check_free_space(file_path, estimated, label=f"download {filename}")
                with tempfile.NamedTemporaryFile(dir=base_dir, prefix=f".{filename}.",
                                                 suffix=".tmp", delete=False) as stream:
                    staged_path = stream.name
                    shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
                    stream.flush()
                    os.fsync(stream.fileno())
            os.replace(staged_path, file_path)
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise OSError(errno.ENOSPC, f"Disk filled while downloading {filename} to {base_dir}", file_path) from error
            raise
        finally:
            if staged_path is not None and os.path.exists(staged_path):
                os.unlink(staged_path)
        print(f"Downloaded to {file_path}")

        # Run the postprocess function if provided
        if postprocess_fn is not None:
            postprocess_fn(file_path)

    return file_path

def print0(s="",**kwargs):
    ddp_rank = int(os.environ.get('RANK', 0))
    if ddp_rank == 0:
        print(s, **kwargs)

def print_banner():
    # Cool DOS Rebel font ASCII banner made with https://manytools.org/hacker-tools/ascii-banner/
    banner = """
                                                       █████                █████
                                                      ░░███                ░░███
     ████████    ██████   ████████    ██████   ██████  ░███████    ██████  ███████
    ░░███░░███  ░░░░░███ ░░███░░███  ███░░███ ███░░███ ░███░░███  ░░░░░███░░░███░
     ░███ ░███   ███████  ░███ ░███ ░███ ░███░███ ░░░  ░███ ░███   ███████  ░███
     ░███ ░███  ███░░███  ░███ ░███ ░███ ░███░███  ███ ░███ ░███  ███░░███  ░███ ███
     ████ █████░░████████ ████ █████░░██████ ░░██████  ████ █████░░███████  ░░█████
    ░░░░ ░░░░░  ░░░░░░░░ ░░░░ ░░░░░  ░░░░░░   ░░░░░░  ░░░░ ░░░░░  ░░░░░░░░   ░░░░░
    """
    print0(banner)

def is_ddp_requested() -> bool:
    """
    True if launched by torchrun (env present), even before init.
    Used to decide whether we *should* initialize a PG.
    """
    return all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))

def is_ddp_initialized() -> bool:
    """
    True if torch.distributed is available and the process group is initialized.
    Used at cleanup to avoid destroying a non-existent PG.
    """
    return dist.is_available() and dist.is_initialized()

def get_dist_info():
    if is_ddp_requested():
        # We rely on torchrun's env to decide if we SHOULD init.
        # (Initialization itself happens in compute init.)
        assert all(var in os.environ for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE'])
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        return True, ddp_rank, ddp_local_rank, ddp_world_size
    else:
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

def compute_init(device_type="cuda", *, cpu_distributed=False): # cuda|cpu|mps
    """Basic initialization that we keep doing over and over, so make common."""

    assert device_type in ["cuda", "mps", "cpu"], "Invalid device type atm"
    if device_type == "cuda":
        assert torch.cuda.is_available(), "Your PyTorch installation is not configured for CUDA but device_type is 'cuda'"
    if device_type == "mps":
        assert torch.backends.mps.is_available(), "Your PyTorch installation is not configured for MPS but device_type is 'mps'"

    # Reproducibility
    # Note that we set the global seeds here, but most of the code uses explicit rng objects.
    # The only place where global rng might be used is nn.Module initialization of the model weights.
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
    # skipping full reproducibility for now, possibly investigate slowdown later
    # torch.use_deterministic_algorithms(True)

    # Start strictly; the resolved precision policy may enable TF32 later.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    # Distributed setup: Distributed Data Parallel (DDP), optional, and requires CUDA
    is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    if is_ddp_requested and device_type == "cpu" and cpu_distributed:
        device = torch.device("cpu")
        dist.init_process_group(backend="gloo")
    elif is_ddp_requested and device_type == "cuda":
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(device)  # make "cuda" default to this device
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    else:
        device = torch.device(device_type) # mps|cpu

    if ddp_rank == 0:
        logger.info(f"Distributed world size: {ddp_world_size}")

    return is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size, device

def compute_cleanup():
    """Companion function to compute_init, to clean things up before script exit"""
    if is_ddp_initialized():
        dist.destroy_process_group()

class DummyWandb:
    """Useful if we wish to not use wandb but have all the same signatures"""
    def __init__(self):
        pass
    def log(self, *args, **kwargs):
        pass
    def finish(self):
        pass

# hardcoded BF16 peak flops for various GPUs
# inspired by torchtitan: https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/utils.py
# and PR: https://github.com/karpathy/nanochat/pull/147
def _matches_gpu(name, patterns):
    # Avoid matching L4 inside L40 or A40 inside A4000.
    if len(patterns) == 1 and patterns[0].isdecimal():
        # A bare consumer model number in the tables denotes the desktop GPU.
        return re.search(r"\b" + patterns[0] + r"(?: gpu)?$", name.strip()) is not None
    return all(re.search(r"\b" + re.escape(p) + r"\b", name) for p in patterns)


def get_peak_flops(device_name: str) -> float:
    name = device_name.lower()

    # Table order matters: more specific patterns first.
    _PEAK_FLOPS_TABLE = (
        # NVIDIA Blackwell
        (["gb200"], 2.5e15),
        (["grace blackwell"], 2.5e15),
        (["b200"], 2.25e15),
        (["b100"], 1.8e15),
        # NVIDIA Hopper
        (["h200", "nvl"], 836e12),
        (["h200", "pcie"], 836e12),
        (["h200"], 989e12),
        (["h100", "nvl"], 835e12),
        (["h100", "pcie"], 756e12),
        (["h100"], 989e12),
        (["h800", "nvl"], 989e12),
        (["h800"], 756e12),
        # NVIDIA Ampere data center
        (["a100"], 312e12),
        (["a800"], 312e12),
        (["a40"], 149.7e12),
        (["a30"], 165e12),
        # NVIDIA Ada data center
        (["l40s"], 362e12),
        (["l40-s"], 362e12),
        (["l40 s"], 362e12),
        (["l40"], 181.05e12),
        (["l4"], 121e12),
        # AMD CDNA accelerators
        (["mi355x"], 2.5e15),
        (["mi325x"], 1.3074e15),
        (["mi355"], 2.5e15),
        (["mi325"], 1.3074e15),
        (["mi300x"], 1.3074e15),
        (["mi300a"], 980.6e12),
        (["mi250x"], 383e12),
        (["mi250"], 362.1e12),
        # Consumer RTX
        (["5090"], 209.5e12),
        (["4090"], 165.2e12),
        (["3090"], 71e12),
    )
    for patterns, flops in _PEAK_FLOPS_TABLE:
        if _matches_gpu(name, patterns):
            return flops
    if "data center gpu max 1550" in name:
        # Ponte Vecchio (PVC) - dynamic based on compute units
        max_comp_units = torch.xpu.get_device_properties("xpu").max_compute_units
        return 512 * max_comp_units * 1300 * 10**6

    # Legacy callers receive inf; hardware_metrics converts this to N/A.
    logger.warning(f"Peak flops undefined for: {device_name}; MFU is unavailable (N/A)")
    return float('inf')

def get_peak_bandwidth(device_name: str) -> float:
    """Peak HBM/GDDR memory bandwidth in bytes/sec. The decode phase of inference
    is memory-bandwidth-bound, so this is the roofline for tokens/sec (see MBU)."""
    name = device_name.lower()

    # Table order matters: more specific patterns first.
    _PEAK_BANDWIDTH_TABLE = (
        # NVIDIA Blackwell (HBM3e)
        (["gb200"], 8.0e12),
        (["grace blackwell"], 8.0e12),
        (["b200"], 8.0e12),
        (["b100"], 8.0e12),
        # NVIDIA Hopper
        (["h200"], 4.8e12),
        (["h100", "nvl"], 3.9e12),
        (["h100", "pcie"], 2.0e12),
        (["h100"], 3.35e12), # SXM
        (["h800", "pcie"], 2.0e12),
        (["h800"], 3.35e12), # SXM
        # NVIDIA Ampere data center. Capacity is required for A100.
        (["a100", "40gb"], 1555e9),
        (["a100", "80gb", "sxm4"], 2039e9),
        (["a100", "80gb", "sxm"], 2039e9),
        (["a100", "80gb", "pcie"], 1935e9),
        (["a800"], 2.0e12),
        (["a40"], 696e9),
        (["a30"], 933e9),
        # NVIDIA Ada data center
        (["l40s"], 864e9),
        (["l40-s"], 864e9),
        (["l40 s"], 864e9),
        (["l40"], 864e9),
        (["l4"], 300e9),
        # AMD CDNA accelerators
        (["mi355x"], 8.0e12),
        (["mi325x"], 6.0e12),
        (["mi355"], 8.0e12),
        (["mi325"], 6.0e12),
        (["mi300x"], 5.3e12),
        (["mi300a"], 5.3e12),
        (["mi250x"], 3.28e12),
        (["mi250"], 3.28e12),
        # Consumer RTX
        (["5090"], 1.79e12),
        (["4090"], 1.01e12),
        (["3090"], 936e9),
    )
    name = re.sub(r"\b(40|80)\s+gb\b", r"\1gb", name)
    for patterns, bandwidth in _PEAK_BANDWIDTH_TABLE:
        if _matches_gpu(name, patterns):
            return bandwidth

    logger.warning(f"Peak bandwidth undefined for: {device_name}; MBU is unavailable (N/A)")
    return float('inf')
