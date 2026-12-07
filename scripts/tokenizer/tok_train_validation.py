import math
import os
import re
from pathlib import Path, PurePosixPath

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


def _cgroup_memory_headroom(proc_self=Path("/proc/self")):
    """Return the tightest remaining RAM across visible Linux memory cgroups."""
    try:
        membership = (proc_self / "cgroup").read_text().splitlines()
        mounts = (proc_self / "mountinfo").read_text().splitlines()
    except FileNotFoundError:
        return None

    groups = {}
    for row in membership:
        _, _, fields = row.partition(":")
        controllers, separator, group = fields.partition(":")
        if separator and group.startswith("/"):
            if not controllers:
                groups["cgroup2"] = PurePosixPath(group)
            elif "memory" in controllers.split(","):
                groups["cgroup"] = PurePosixPath(group)

    headroom = None
    for row in mounts:
        before, separator, after = row.partition(" - ")
        mount_fields = before.split()
        fs_fields = after.split()
        if not separator or len(mount_fields) < 5 or len(fs_fields) < 3:
            continue
        family = fs_fields[0]
        group = groups.get(family)
        if group is None or (family == "cgroup" and "memory" not in fs_fields[2].split(",")):
            continue
        root, mount = (
            re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)
            for field in mount_fields[3:5]
        )
        mount = Path(mount)
        try:
            relative = group.relative_to(PurePosixPath(root))
        except ValueError:
            if group != PurePosixPath("/"):
                continue
            relative = PurePosixPath(".")  # cgroup namespace rooted at this mount
        location = mount.joinpath(*relative.parts)
        if family == "cgroup2":
            limit_name, usage_name = "memory.max", "memory.current"
        else:
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        for directory in (location, *location.parents):
            try:
                raw_limit = (directory / limit_name).read_text().strip()
            except FileNotFoundError:
                raw_limit = "max"
            if raw_limit != "max":
                try:
                    limit = int(raw_limit)
                    if limit < 0:
                        raise ValueError
                    if family == "cgroup2" or limit < 2**60:
                        used = int((directory / usage_name).read_text().strip())
                        if used < 0:
                            raise ValueError
                        remaining = max(0, limit - used)
                        headroom = remaining if headroom is None else min(headroom, remaining)
                except (ValueError, OSError) as exc:
                    raise ValueError(f"Unable to determine cgroup memory headroom at {directory}") from exc
            if directory == mount:
                break
    return headroom


def tokenizer_training_resource_preflight(*, memory_budget_gib=None):
    """Resolve the strictest host, container and user memory budget."""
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
    cgroup_bytes = _cgroup_memory_headroom()
    budgets = {"available_ram": available_bytes} if memory_budget_gib != 0 else {}
    if memory_budget_gib:
        budgets["user"] = int(memory_budget_gib * GIB)
    if cgroup_bytes is not None:
        budgets["cgroup"] = cgroup_bytes
    budget_source = min(budgets, key=budgets.get) if budgets else "user"
    budget_bytes = budgets.get(budget_source, 0)

    safe_budget_bytes = budget_bytes * 9 // 10
    if safe_budget_bytes == 0 and budgets:
        raise ValueError("Available RAM is too small to provide a positive RustBPE memory limit")
    return {
        "safe_budget_bytes": safe_budget_bytes,
        "budget_bytes": budget_bytes,
        "budget_source": budget_source,
        "available_ram_bytes": available_bytes,
        "cgroup_available_bytes": cgroup_bytes,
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
