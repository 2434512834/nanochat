"""Static BASE placement for native/plain dense MHA/GQA and routed FFNs."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from math import prod

from nanochat.ffn import get_ffn_activation
from nanochat.model_config import GPTConfig, bind_model_config, ffn_width
from nanochat.training_config import accumulation_plan
from nanochat.training_routes.rotary import rotary_limits

from .collectives import communication_plan
from .resources import adamw_sharded, estimate_memory
from .topology import ParallelConfig, ParallelLayout


@dataclass(frozen=True)
class Training:
    gpus_per_node: int
    device_batch_size: int
    total_batch_size: int
    available_mib: int | None = None
    strict_replay: bool = False

    def __post_init__(self):
        if type(self.strict_replay) is not bool:
            raise ValueError("strict_replay must be boolean")
        if type(self.gpus_per_node) is not int or self.gpus_per_node < 1:
            raise ValueError("invalid gpus_per_node")
        if self.available_mib is not None and (type(self.available_mib) is not int or self.available_mib < 1):
            raise ValueError("invalid available_mib")


def _inputs(config):
    if not isinstance(config, dict) or set(config) != {"parallel", "model", "training"}:
        raise ValueError("expected parallel, model and training objects")
    try:
        p = ParallelLayout(**config["parallel"])
        m = GPTConfig(**config["model"])
        t = Training(**config["training"])
        model = bind_model_config(m)
    except (TypeError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"invalid plan fields: {exc}") from exc
    if p.local_size != t.gpus_per_node:
        raise ValueError("nodes × gpus_per_node must equal DP × PP × CP × TP")
    if p.world_size > 16384:
        raise ValueError("explicit static rank inventory supports up to 16384 ranks")
    if p.pipeline_parallel > m.n_layer:
        raise ValueError("pipeline_parallel would create an empty stage")
    if not m.compute_dtype:
        raise ValueError("set an explicit model.compute_dtype")
    if (
        m.text_profile not in ("native", "plain")
        or m.attention_variant
        or m.dsa_top_k
        or m.use_mla
        or m.qsa_budget
        or m.ngram_buckets
        or m.mtp_attention
        or m.residual_mode != "standard"
        or m.gated_residual
        or m.residual_span
        or m.expert_latent_dim
        or m.attention_output_gate
    ):
        raise ValueError("static inventory requires native/plain MHA/GQA and standard dense or routed FFNs")
    p.check_experts(m.experts)
    if (p.fsdp or p.reducer == "ddp") and m.experts:
        raise ValueError("FSDP2 and DDP require dense BF16/FP32")
    if p.fsdp and (m.uses_learned_rms_norm or m.uses_learned_qk_norm):
        raise ValueError("FSDP2 block sharding requires two-dimensional block parameters")
    if any(
        width % p.tensor_parallel
        for width in (m.n_head, m.n_kv_head, ffn_width(m), m.expert_hidden_dim or ffn_width(m))
    ):
        raise ValueError("TP must divide query heads, KV heads and FFN widths without replication")
    if m.sequence_len % (p.context_parallel * p.sequence_parallel):
        raise ValueError("sequence_len must divide evenly over CP × SP")
    return p, m, t, model


def _mesh(p, m):
    # Lexicographic PP, DP, CP, TP. EP reuses DP, SP reuses TP.
    groups = defaultdict(list)
    ranks = []
    width = m.sequence_len // p.context_parallel
    span = width // p.sequence_parallel
    experts = m.experts // p.expert_parallel
    tp_slices = {
        "query_heads": m.n_head // p.tensor_parallel,
        "kv_heads": m.n_kv_head // p.tensor_parallel,
        "ffn_hidden": ffn_width(m) // p.tensor_parallel,
        "expert_hidden": (m.expert_hidden_dim or ffn_width(m)) // p.tensor_parallel if m.experts else 0,
    }
    axes = (p.pipeline_parallel, p.data_parallel, p.context_parallel, p.tensor_parallel)
    for rank, (pp, dp, cp, tp) in enumerate(product(*(range(size) for size in axes))):
        start = cp * width + (tp % p.sequence_parallel) * span
        expert = (dp % p.expert_parallel) * experts
        ranks.append(
            {
                "rank": rank,
                "node": rank // p.local_size,
                "local_rank": rank % p.local_size,
                "pp": pp,
                "dp": dp,
                "cp": cp,
                "tp": tp,
                "tokens": [start, start + span],
                "experts": [expert, expert + experts],
                "tp_slices": {k: [tp * n, (tp + 1) * n] for k, n in tp_slices.items()},
            }
        )
        if p.data_parallel > 1:
            groups[f"dp:{pp}:{cp}:{tp}"].append(rank)
        if p.context_parallel > 1:
            groups[f"cp:{pp}:{dp}:{tp}"].append(rank)
        if p.tensor_parallel > 1:
            groups[f"tp:{pp}:{dp}:{cp}"].append(rank)
        for edge in (pp - 1, pp):
            if 0 <= edge < p.pipeline_parallel - 1:
                groups[f"pp:{edge}:{dp}:{cp}:{tp}"].append(rank)
    return ranks, dict(groups)


def _stage(p, m, t, index):
    """Plan local shapes before DP sharding. Count shared Muon groups by shape."""
    depth, extra = divmod(m.n_layer, p.pipeline_parallel)
    lo = depth * index + min(index, extra)
    hi = lo + depth + int(index < extra)
    count = hi - lo
    routed = max(0, hi - max(lo, m.first_dense_layers)) if m.experts else 0
    d, tp, dp = m.n_embd, p.tensor_parallel, p.data_parallel
    kv = m.attention_head_dim * m.n_kv_head // tp
    vocab = (m.vocab_size + 63) // 64 * 64
    tensors, buckets, adam = [], Counter(), []

    def add(name, shape, n=1, kind=None, dtype="float32"):
        if n:
            tensors.append({"name": name, "shape": list(shape), "count": n, "kind": kind or "adamw", "dtype": dtype})
            if kind is None:
                # Keep the BASE AdamW family order before the sorted block matrix groups.
                adam.append((("adamw", shape, dtype), n))
            elif kind != "frozen":
                buckets[kind, shape, dtype] += n

    if hi == m.n_layer:
        add("lm_head", (vocab, d))
    if lo == 0:
        dtype = "bfloat16" if m.embedding_precision == "A" and m.compute_dtype == "bfloat16" else "float32"
        add("wte", (vocab, d), dtype=dtype)
        if m.conditional_embedding:
            add("control", (d, 4))
    if m.text_profile == "native":
        add("resid_and_x0", (count,), 2, kind=None if m.residual_lambda else "frozen")
        if lo == 0:
            smear_kind = None if m.smear else "frozen"
            add("smear_gate", (1, 24), kind=smear_kind)
            add("smear_lambda", (1,), kind=smear_kind)
        if hi == m.n_layer:
            add("backout_lambda", (1,), kind=None if m.backout_layer is not None else "frozen")
    if m.uses_learned_rms_norm:
        add("block_norm", (d,), 2 * count)
        if hi == m.n_layer:
            add("final_norm", (d,))
    if m.uses_learned_qk_norm:
        add("query_key_norm", (m.attention_head_dim,), 2 * count)

    matrix = "muon"
    add("q", (d // tp, d), count, matrix)
    add("kv", (kv, d), 2 * count, matrix)
    add("output", (d, d // tp), count, matrix)
    add("router", (m.experts, d), routed, matrix)
    gates = 1 + int(get_ffn_activation(m.ffn_activation).gated)
    for name, copies, hidden, kind in (
        ("ffn", count - routed + routed * int(m.shared_expert), ffn_width(m), matrix),
        (
            "expert",
            routed * m.experts // p.expert_parallel,
            m.expert_hidden_dim or ffn_width(m),
            "private" if p.expert_parallel > 1 else matrix,
        ),
    ):
        add(name + "_in", (hidden // tp, d), copies * gates, kind)
        add(name + "_out", (d, hidden // tp), copies, kind)

    ownership = []
    for (kind, shape, dtype), n in adam + sorted(buckets.items(), key=lambda row: (row[0][1], row[0][0])):
        rows, slots, padded = shape[0], n, n
        if kind == "adamw" and adamw_sharded(shape, dp):
            rows //= dp
        if kind == "muon":
            slots = (n + dp - 1) // dp
            padded = slots * dp
            if p.fsdp and shape[0] % dp:
                raise ValueError(f"FSDP2 cannot evenly shard rows of {shape} over {dp} ranks")
        ownership.append(
            {
                "kind": kind,
                "shape": list(shape),
                "dtype": dtype,
                "count": n,
                "optimizer_rows": rows,
                "slots_per_rank": slots,
                "padding": padded - n,
                "matrix_owners": [[min(r * slots, n), min((r + 1) * slots, n)] for r in range(dp)]
                if kind == "muon"
                else None,
                "parameter_rows": shape[0] // dp if p.fsdp and kind == "muon" else shape[0],
            }
        )
    rotary_width = int(m.attention_head_dim * (m.position.partial_rotary_factor if m.position else 1))
    rotary_rows = rotary_limits(m)[0]
    if m.qsa_dynamic_rope:
        # Initial allocation can grow during the very first training batch.
        rotary_rows = max(m.sequence_len, 2 * rotary_rows)
    buffers = rotary_rows * rotary_width * (4 if m.compute_dtype == "float32" else 2)
    if m.router_bias_rate:
        buffers += 4 * routed * m.experts
    replicated_shapes = ((x["shape"], x["count"], x["kind"] != "frozen") for x in tensors if x["kind"] != "private")
    private_shapes = ((x["shape"], x["count"], True) for x in tensors if x["kind"] == "private")
    memory = estimate_memory(p, replicated_shapes, buffers, private_shapes=private_shapes)
    required = sum(memory.values())
    if t.available_mib is not None and required > t.available_mib << 20:
        raise ValueError(f"stage {index} requires {required} bytes, exceeding available_mib")
    return {
        "index": index,
        "layers": [lo, hi],
        "routed_layers": routed,
        "tensors": tensors,
        "local_parameters_before_fsdp": sum(prod(x["shape"]) * x["count"] for x in tensors),
        "ownership": ownership,
        "estimated_bytes": memory,
        "required_bytes": required,
    }


def build_plan(config):
    p, m, t, model = _inputs(config)
    local, batch, steps = accumulation_plan(t.total_batch_size, t.device_batch_size, m.sequence_len, p.data_parallel)
    ranks, groups = _mesh(p, m)
    stages = [_stage(p, m, t, i) for i in range(p.pipeline_parallel)]
    guards = []
    try:
        ParallelConfig(**asdict(p))
    except ValueError as exc:
        guards.append(str(exc))
    if not p.activation_mib:
        guards.append("CUDA admission requires a measured activation_mib")
    checkpoint = {
        "optimizer_ranks": list(range(p.world_size)),
        "model_config_sha256": model["model_config_sha256"],
        "parallel": dict(format="base-parallel-v1", strict_replay=t.strict_replay, **asdict(p)),
        "requires_rank_rng_and_cursor": True,
        "native_layout": p.world_size == p.data_parallel and p.data_parallel > 1,
    }
    return {
        "format": "nanochat-static-plan-v1",
        "static_only": True,
        "runtime_verified": False,
        "runtime_guards": guards,
        "world_size": p.world_size,
        "ranks": ranks,
        "stages": stages,
        "model": model,
        "training": asdict(t),
        "checkpoint": checkpoint,
        "batch": {"tokens_per_replica": local, "global_microbatch_tokens": batch, "accumulation_steps": steps},
        "communication": communication_plan(p, m, t, groups, stages, steps),
    }
