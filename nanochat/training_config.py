"""Small, side-effect-free checks shared by training entry points."""

from nanochat.length_warmup import LengthPlan
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE

DEFAULT_VOCAB_SIZE = 32_768
BASE_REFERENCE_BATCH_SIZE = 2**19
BASE_DEFAULT_DATA_RATIO = 12
FP8_RECIPE = "tensorwise"


def align_base_batch_size(batch_size: int, microbatch_tokens: int) -> int:
    """Round the automatic batch to the nearest positive whole microbatch."""
    return max(1, (batch_size + microbatch_tokens // 2) // microbatch_tokens) * microbatch_tokens


def flops_budget_steps(target_flops, flops_per_token, total_batch_size):
    """Count complete updates without rounding a partial step up."""
    if not (0 < target_flops < float("inf")) or flops_per_token <= 0 or total_batch_size <= 0:
        raise ValueError("FLOPs budget, token cost and batch must be positive and finite")
    numerator, denominator = target_flops.as_integer_ratio()
    return numerator // (denominator * flops_per_token * total_batch_size)


class TrainingComputePlan:
    """Price complete optimizer updates using the sequence shapes they execute."""

    def __init__(self, model, batch_size, length_warmup, formula, *, mtp_depth=0):
        self.maximum = model.config.sequence_len
        self.batch_size = batch_size
        self.rows, remainder = divmod(batch_size, self.maximum)
        if self.rows < 1 or remainder:
            raise ValueError("FLOPs budget requires complete sequence rows")
        self.length_plan = LengthPlan.parse(length_warmup, self.maximum, None, batch_size) if length_warmup else None
        self.stages = self.length_plan.stages if self.length_plan else ((0, self.maximum),)
        lengths = {size for _, length in self.stages for size in (length, self.maximum % length) if size}
        self.row_costs = {}
        for length in sorted(lengths):
            if formula == LEGACY_FLOPS_ESTIMATE:
                cost = model.estimate_flops(sequence_len=length) * length
            else:
                report = model.compute_estimate_report(length, formula=formula, mtp_depth=mtp_depth)
                cost = report["estimated_flops"]
                if cost is None:
                    raise ValueError(f"Incomplete logical FLOPs estimate: {', '.join(report['unestimated'])}")
            self.row_costs[length] = cost

    def update_cost(self, step):
        length = self.length_plan.active(step) if self.length_plan else self.maximum
        full, tail = divmod(self.maximum, length)
        row_cost = full * self.row_costs[length] + self.row_costs.get(tail, 0)
        return self.rows * row_cost

    def total_cost(self, steps):
        return sum((min(stop, steps) - start) * self.update_cost(start)
                   for (start, _), (stop, _) in zip(self.stages, self.stages[1:] + ((steps, None),))
                   if start < steps)

    def budget_steps(self, target_flops):
        if not 0 < target_flops < float("inf"):
            raise ValueError("FLOPs budget must be positive and finite")
        numerator, denominator = target_flops.as_integer_ratio()
        remaining = numerator // denominator
        for index, (start, _) in enumerate(self.stages):
            cost = self.update_cost(start)
            count = remaining // cost
            if index + 1 == len(self.stages):
                return start + count
            span = self.stages[index + 1][0] - start
            if count < span:
                return start + count
            remaining -= span * cost


def base_batch_lr_scale(total_batch_size: int) -> float:
    if type(total_batch_size) is not int or total_batch_size <= 0:
        raise ValueError("Base total batch size must be a positive integer")
    return (total_batch_size / BASE_REFERENCE_BATCH_SIZE) ** 0.5


def validate_distributed_launch(environ, device_type: str, *, cpu_distributed=False) -> int:
    """Reject partial or unusable torchrun settings before compute initialization."""
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present = tuple(name in environ for name in names)
    if any(present) and not all(present):
        raise ValueError("torchrun requires RANK, LOCAL_RANK, and WORLD_SIZE together")
    if not any(present):
        return 1
    try:
        rank, local_rank, world_size = (int(environ[name]) for name in names)
    except ValueError as error:
        raise ValueError("torchrun rank and world size values must be integers") from error
    if world_size <= 0 or rank < 0 or rank >= world_size or local_rank < 0:
        raise ValueError("torchrun requires WORLD_SIZE > 0 and valid nonnegative ranks")
    if world_size > 1 and device_type != "cuda" and not (cpu_distributed and device_type == "cpu"):
        raise ValueError("multi-rank training currently requires CUDA")
    return world_size


def head_layout(depth: int, aspect_ratio: int, head_dim: int, kv_heads: int | None):
    """Return the aligned model width and valid query/KV head counts."""
    for name, value in (("depth", depth), ("aspect_ratio", aspect_ratio), ("head_dim", head_dim)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if head_dim % 2:
        raise ValueError("head_dim must be even for rotary embeddings")
    base_dim = depth * aspect_ratio
    num_heads = (base_dim + head_dim - 1) // head_dim
    model_dim = num_heads * head_dim
    if model_dim < 24:
        raise ValueError("model width must be at least 24 for Smear")
    num_kv_heads = num_heads if kv_heads is None else kv_heads
    if (type(num_kv_heads) is not int or num_kv_heads <= 0
            or num_kv_heads > num_heads or num_heads % num_kv_heads):
        raise ValueError(
            f"{num_kv_heads} KV heads must divide {num_heads} query heads; "
            "select MHA or adjust depth, aspect ratio, or head dimension"
        )
    return model_dim, num_heads, num_kv_heads


def accumulation_plan(total_batch_size: int, device_batch_size: int,
                      sequence_len: int, world_size: int):
    """Return per-rank/global microbatch tokens and accumulation steps."""
    for name, value in (
        ("total_batch_size", total_batch_size),
        ("device_batch_size", device_batch_size),
        ("sequence_len", sequence_len),
        ("world_size", world_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    local_tokens = device_batch_size * sequence_len
    world_tokens = local_tokens * world_size
    if total_batch_size % world_tokens:
        lower = (total_batch_size // world_tokens) * world_tokens
        upper = lower + world_tokens
        choices = f"{lower} or {upper}" if lower else str(upper)
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be a multiple of "
            f"device_batch_size × sequence_len × world_size ({world_tokens}); "
            f"nearby valid value(s): {choices}"
        )
    return local_tokens, world_tokens, total_batch_size // world_tokens


def validate_sft_context_length(effective: int, checkpoint_capacity: int) -> None:
    """A shorter SFT row fits an existing model's attention and RoPE capacity."""
    if (type(effective) is not int or type(checkpoint_capacity) is not int
            or not 1 <= effective <= checkpoint_capacity):
        raise ValueError(
            f"effective max_seq_len must be between 1 and checkpoint model context "
            f"{checkpoint_capacity}, got {effective}"
        )
