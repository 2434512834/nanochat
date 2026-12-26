"""Logical communication templates and pure order/split checks. No process groups."""

import json
import math
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise


def validate_exchanges(sent, received, routes):
    """Check an EP count exchange, including the empty destination case."""
    if not isinstance(sent, list) or not sent or type(routes) is not int or routes < 0:
        raise ValueError("expected per-peer route counts and a nonnegative route total")
    world = len(sent)
    for matrix in (sent, received):
        if (
            not isinstance(matrix, list)
            or len(matrix) != world
            or any(
                not isinstance(row, list) or len(row) != world or any(type(v) is not int or v < 0 for v in row)
                for row in matrix
            )
        ):
            raise ValueError("expected square nonnegative AllToAll split matrices")
    if any(sum(row) != routes for row in sent) or received != [list(row) for row in zip(*sent)]:
        raise ValueError("AllToAll route totals or send/receive splits differ")


def gradient_reference(sums, targets):
    """CPU reference for one scalar gradient over a whole accumulation window."""
    if (
        not sums
        or len(sums) != len(targets)
        or any(type(t) is not int or t < 0 for t in targets)
        or any(
            type(g) not in (float, int) or not math.isfinite(g) or (not t and g != 0) for g, t in zip(sums, targets)
        )
    ):
        raise ValueError("missing, nonfinite or inconsistent gradient/target counts")
    total = sum(targets)
    if not total:
        raise ValueError("zero valid targets: no optimizer update")
    return math.fsum(g / total for g in sums)


def validate_order(groups, events, order):
    """Build blocking dependencies across overlapping communicators, then check for cycles."""
    if not isinstance(order, list) or not order:
        raise ValueError("missing rank trace")
    expected = [set() for _ in order]
    for group in groups.values():
        if (
            not group
            or any(type(r) is not int or not 0 <= r < len(order) for r in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("invalid communicator membership")
    graph = TopologicalSorter()
    for event_id, event in enumerate(events):
        members = groups[event["group"]]
        for rank in members:
            expected[rank].add(event_id)
        graph.add(event_id)
    for rank, sequence in enumerate(order):
        if (
            not isinstance(sequence, list)
            or any(type(i) is not int for i in sequence)
            or len(sequence) != len(expected[rank])
            or set(sequence) != expected[rank]
        ):
            raise ValueError(f"rank {rank} missing, extra or duplicate collective")
        for before, after in pairwise(sequence):
            graph.add(after, before)
    try:
        tuple(graph.static_order())
    except CycleError as exc:
        raise ValueError(f"collective order has a wait cycle: {exc.args[1]}") from exc


def check_trace(expected, trace):
    """Compare an independent logical trace against the planned template."""
    if not isinstance(trace, dict) or set(trace) != {"groups", "events", "order"}:
        raise ValueError("trace requires groups, events and order")
    for key in ("groups", "events"):
        if json.dumps(trace[key], sort_keys=True, allow_nan=False) != json.dumps(expected[key], sort_keys=True):
            raise ValueError(f"collective {key} differ from contract")
    if not isinstance(trace["order"], list) or len(trace["order"]) != len(expected["order"]):
        raise ValueError("rank trace count differs from world size")
    validate_order(expected["groups"], expected["events"], trace["order"])
    if trace["order"] != expected["order"]:
        raise ValueError("collective order differs from contract")


def communication_plan(p, m, t, groups, stages, steps):
    """Logical dependencies, not a prediction of framework bucket/prefetch timing."""
    events = []
    order = [[] for _ in range(p.world_size)]
    tokens = t.device_batch_size * m.sequence_len // p.context_parallel
    hidden = tokens * m.n_embd
    kv = 2 * tokens * m.n_kv_head * m.attention_head_dim // p.tensor_parallel
    dtype = m.compute_dtype

    def emit(group, operation, name, elements, repeat=1, dtype="float32", reduction=None):
        if not repeat:
            return
        if operation == "ReduceScatter" and elements % len(groups[group]):
            raise ValueError("ReduceScatter input cannot be split evenly")
        for rank in groups[group]:
            order[rank].append(len(events))
        events.append(
            {
                "group": group,
                "operation": operation,
                "name": name,
                "input_elements": elements,
                "repeat": repeat,
                "dtype": dtype,
                "reduction": reduction,
            }
        )

    for forward in (True, False):
        phase = "forward" if forward else "backward"
        for group in groups if forward else reversed(groups):
            axis, stage_id, *_ = group.split(":")
            stage = stages[int(stage_id)]
            lo, hi = stage["layers"]
            layers = (hi - lo) * steps
            routed = stage["routed_layers"] * steps
            if axis == "pp":
                # Native x0 and the cached backout hidden state also cross stage boundaries.
                backout = m.n_layer // 2 if m.backout_mode == "legacy" else (m.n_layer - 1) // 2
                streams = 1 if m.text_profile == "plain" else 2 + int(hi > backout)
                emit(group, "SendRecv", phase, streams * hidden // p.sequence_parallel, steps, dtype)
            elif axis == "tp":
                if p.sequence_parallel > 1:
                    emit(group, "AllGather", phase + "_sequence", hidden // p.sequence_parallel, 2 * layers, dtype)
                    emit(group, "ReduceScatter", phase + "_sequence", hidden, 2 * layers, dtype, "sum")
                else:
                    emit(group, "AllReduce", phase + "_partial", hidden, 2 * layers, dtype, "sum")
            elif axis == "cp":
                if forward:
                    emit(group, "AllGather", "context_kv", kv, layers, dtype)
                else:
                    emit(group, "ReduceScatter", "context_kv_grad", kv * p.context_parallel, layers, dtype, "sum")
            elif p.fsdp:
                for bucket in stage["ownership"]:
                    if bucket["kind"] == "muon":
                        size = math.prod(bucket["shape"])
                        count = steps * bucket["count"]
                        emit(group, "AllGather", phase + "_rows", size // p.data_parallel, count)
                        if not forward:
                            emit(group, "ReduceScatter", "block_grad", size, count, reduction="avg")
            elif p.expert_parallel > 1 and routed:
                if forward:
                    emit(group, "AllToAll", "expert_counts", m.experts, routed, "int64")
                # Return payload sizes depend on the counts exchange, even for an empty expert.
                emit(group, "AllToAll", phase + "_dispatch", hidden * m.expert_top_k, routed, dtype)
                emit(group, "AllToAll", phase + "_return", "received_routes × n_embd", routed, dtype)

    for group in groups:
        axis, stage_id, *_ = group.split(":")
        if axis == "cp":
            emit(group, "AllReduce", "context_valid_targets", 1, dtype="int64", reduction="sum")
            for b in stages[int(stage_id)]["ownership"]:
                rows = b["parameter_rows"] if p.fsdp else b["shape"][0]
                emit(
                    group,
                    "AllReduce",
                    "context_grad",
                    rows * math.prod(b["shape"][1:]),
                    b["count"],
                    b["dtype"],
                    "sum",
                )

    for group in groups:
        axis, stage_id, *_ = group.split(":")
        if axis != "dp":
            continue
        buckets = stages[int(stage_id)]["ownership"]
        if p.reducer == "ddp":
            for b in buckets:
                emit(group, "AllReduce", "ddp_grad", math.prod(b["shape"]), b["count"], b["dtype"], "avg")
        emit(group, "AllReduce", "global_valid_targets", 1, dtype="int64", reduction="sum")
        emit(group, "AllReduce", "invalid_gradient_vote", 1, dtype="int32", reduction="max")
        writes = []
        for b in buckets:
            kind = b["kind"]
            if kind == "private":
                continue  # Reverse EP exchange summed the contributions. Divide locally by DP once.
            size = math.prod(b["shape"])
            count = b["count"]
            if p.fsdp and kind == "muon":
                part = b["slots_per_rank"] * size
                emit(group, "AllToAll", "gradient_rows_to_owners", part)
                writes.extend(
                    [
                        ("AllToAll", "parameter_rows_to_owners", part, 1, b["dtype"]),
                        ("AllToAll", "owners_to_rows", part, 1, b["dtype"]),
                    ]
                )
                continue
            if kind == "muon":
                size *= count + b["padding"]
                count = 1
            sharded = kind == "muon" or b["optimizer_rows"] != b["shape"][0]
            if p.reducer != "ddp":
                emit(
                    group, "ReduceScatter" if sharded else "AllReduce", kind + "_grad", size, count, b["dtype"], "avg"
                )
            if sharded:
                writes.append(("AllGather", kind + "_weights", size // p.data_parallel, count, b["dtype"]))
        emit(group, "AllReduce", "gradient_norm_squared", 1, reduction="sum")
        for write in writes:
            emit(group, *write)

    validate_order(groups, events, order)
    return {"groups": groups, "events": events, "order": order}
