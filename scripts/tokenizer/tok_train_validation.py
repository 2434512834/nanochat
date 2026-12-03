import math
import os

from nanochat.fingerprints import MAX_INT32_VOCAB_SIZE
from nanochat.tokenizer.tokenizer import BYTE_VOCAB_SIZE, MAX_U64, TOKENIZER_ADDED_TOKENS

GIB = 1024**3


def _validate_memory_budget_gib(value, *, option_name):
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or value < 0
    ):
        raise ValueError(f"{option_name} must be finite and non-negative")
    if value >= (MAX_U64 + 1) // GIB:
        raise ValueError(f"{option_name} must be <= {MAX_U64 / GIB:.2f} GiB")
    if 0 < value < 2 / GIB:
        raise ValueError(f"{option_name}: a positive budget must be at least 2 bytes")
    return float(value)


def validate_vocab_size(vocab_size):
    if vocab_size is None:
        return
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise ValueError("--vocab-size must be an integer")
    if vocab_size > MAX_INT32_VOCAB_SIZE:
        raise ValueError(
            f"--vocab-size must be <= {MAX_INT32_VOCAB_SIZE} because token id "
            f"sidecars use signed int32 storage, got {vocab_size}"
        )
    min_vocab_size = BYTE_VOCAB_SIZE + len(TOKENIZER_ADDED_TOKENS) + 1
    if vocab_size < min_vocab_size:
        raise ValueError(f"--vocab-size must be >= {min_vocab_size}, got {vocab_size}")


def validate_args(args):
    if isinstance(args.max_chars, bool) or not isinstance(args.max_chars, int):
        raise ValueError("--max-chars must be an integer")
    if args.max_chars <= 0:
        raise ValueError(f"--max-chars must be > 0, got {args.max_chars}")
    if args.max_chars > MAX_U64:
        raise ValueError(f"--max-chars must be <= {MAX_U64}, got {args.max_chars}")
    if isinstance(args.doc_cap, bool) or not isinstance(args.doc_cap, int):
        raise ValueError("--doc-cap must be an integer")
    if args.doc_cap <= 0:
        raise ValueError(f"--doc-cap must be > 0, got {args.doc_cap}")
    if (
        isinstance(args.native_buffer_size, bool)
        or not isinstance(args.native_buffer_size, int)
        or args.native_buffer_size <= 0
    ):
        raise ValueError("--native-buffer-size must be a positive integer")
    validate_vocab_size(args.vocab_size)
    _validate_memory_budget_gib(
        args.memory_preflight_gib,
        option_name="--memory-preflight-gib",
    )


def tokenizer_training_resource_preflight(*, memory_budget_gib=None):
    """Resolve the host-memory budget enforced by RustBPE."""
    memory_budget_gib = _validate_memory_budget_gib(
        memory_budget_gib,
        option_name="memory_budget_gib",
    )
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        virtual_memory = psutil.virtual_memory()
        swap_memory = psutil.swap_memory()
        available_bytes = max(0, int(virtual_memory.available))
        free_swap_bytes = max(0, int(getattr(swap_memory, "free", 0)))
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
            available_pages = os.sysconf("SC_AVPHYS_PAGES") if hasattr(os, "sysconf") else 0
        except (OSError, ValueError):
            page_size = 4096
            available_pages = 0
        available_bytes = max(0, int(page_size) * int(available_pages))
        free_swap_bytes = 0
    if memory_budget_gib is None:
        budget_bytes = available_bytes
        budget_source = "available_ram"
    else:
        budget_bytes = int(memory_budget_gib * GIB)
        budget_source = "user"

    safe_budget_bytes = budget_bytes * 9 // 10
    if safe_budget_bytes == 0 and memory_budget_gib != 0:
        raise ValueError("Available RAM is too small to provide a positive RustBPE memory limit")
    return {
        "safe_budget_bytes": safe_budget_bytes,
        "budget_bytes": budget_bytes,
        "budget_source": budget_source,
        "available_ram_bytes": available_bytes,
        "free_swap_bytes": free_swap_bytes,
    }


def native_training_memory_limit(resource_preflight):
    """Convert the host preflight budget into the RustBPE hard-limit contract."""
    if not isinstance(resource_preflight, dict):
        raise ValueError("resource_preflight must be a dictionary")
    safe_budget_bytes = resource_preflight.get("safe_budget_bytes")
    if (
        isinstance(safe_budget_bytes, bool)
        or not isinstance(safe_budget_bytes, int)
        or safe_budget_bytes < 0
        or safe_budget_bytes > MAX_U64
    ):
        raise ValueError(
            f"resource_preflight.safe_budget_bytes must be an integer in [0, {MAX_U64}]"
        )
    return safe_budget_bytes or None
