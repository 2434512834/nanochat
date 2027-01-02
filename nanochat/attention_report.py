"""Persist each rank's attention selection and probe, including failed launches."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from uuid import uuid4
from collections import Counter

import torch

from nanochat.attention.config import (
    ATTENTION_STATUS, BLOCKS, DSA_BACKEND_STATUS, LINEAR, LINEAR_HYBRIDS, QSA_BACKEND_STATUS, QSA_DEFAULTS,
)


SDPA_OPERATORS = {
    "aten::_scaled_dot_product_attention_math": "sdpa-math",
    "aten::_scaled_dot_product_flash_attention": "sdpa-flash",
    "aten::_scaled_dot_product_flash_attention_for_cpu": "sdpa-cpu-flash",
    "aten::_scaled_dot_product_efficient_attention": "sdpa-efficient",
    "aten::_scaled_dot_product_cudnn_attention": "sdpa-cudnn",
}


def _is_backward_event(event):
    parent = event.cpu_parent
    while parent is not None:
        if parent.name.startswith("autograd::engine::evaluate_function:"):
            return True
        parent = parent.cpu_parent
    return False


def qsa_execution(model):
    """Only include paths observed on completed attention calls."""
    return {str(i): block.attn.last_qsa_backend for i, block in enumerate(model.transformer.h)
            if getattr(block.attn, "last_qsa_backend", None) is not None}


def profile_attention_call(model, run, *, requested, document_mask=False, logical_forward_flops=None):
    """Observe an untimed call in the caller's training or inference context."""
    layers = [block.attn for block in model.transformer.h]
    markers = {f"nanochat.attention.{i}": i for i in range(len(layers))}
    scopes, handles = {}, []

    def enter(index, name):
        def begin(*_):
            scope = torch.profiler.record_function(name)
            scope.__enter__()
            scopes[index] = scope
        return begin

    def exit_layer(index):
        def end(*_):
            scope = scopes.pop(index, None)
            if scope is not None:
                scope.__exit__(None, None, None)
        return end

    try:
        for name, index in markers.items():
            handles.append(layers[index].register_forward_pre_hook(enter(index, name)))
            handles.append(layers[index].register_forward_hook(exit_layer(index), always_call=True))
        activities = [torch.profiler.ProfilerActivity.CPU]
        if model.get_device().type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities,
                                    with_flops=logical_forward_flops is not None) as trace:
            run()
    finally:
        for handle in handles:
            handle.remove()
    operators = [Counter() for _ in layers]
    indexed_layers = set()
    matmul_flops = Counter()
    backward_operators = Counter()
    for event in trace.events():
        op = event.name
        if "scaled_dot_product" in op and "backward" in op:
            backward_operators[op] += 1
        if (logical_forward_flops is not None and event.flops
                and op in ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm")
                and not _is_backward_event(event)):
            matmul_flops[op] += event.flops
        indexed = [kernel.name for kernel in event.kernels if "_qsa_indexed" in kernel.name]
        if indexed and _is_backward_event(event):
            backward_operators.update(indexed)
        if not (indexed or "scaled_dot_product" in op or "flash_attn" in op or "triton" in op.lower()
                or op in ("aten::bmm", "aten::topk", "aten::sort", "aten::gather", "aten::einsum")):
            continue
        parent = event.cpu_parent
        while parent is not None and parent.name not in markers:
            parent = parent.cpu_parent
        if parent is not None:
            layer = markers[parent.name]
            operators[layer][op] += 1
            if indexed:
                indexed_layers.add(layer)
    observed = [{SDPA_OPERATORS[operator] for operator in layer if operator in SDPA_OPERATORS}
                for layer in operators]
    for layer in indexed_layers:
        observed[layer].add("triton-indexed")
    result = dict(requested=requested, resolved=model.attention_backend,
                observed_backends=sorted(set().union(*observed)), backward_operators=dict(backward_operators),
                document_mask=document_mask, dtype=str(model.compute_dtype),
                qsa_tie_policy=model.config.qsa_tie_policy if model.config.qsa_budget is not None else None,
                layers=[dict(layer=i, implementation=type(layer).__name__, operators=dict(operators[i]),
                             observed_backends=sorted(observed[i]),
                             recurrent=getattr(layer, "last_gdn_backend", None),
                             qsa=getattr(layer, "last_qsa_backend", None),
                             configured_full_sequence=getattr(layer, "full_sequence_backend", None))
                        for i, layer in enumerate(layers)], compiled=False, graph=False)
    if logical_forward_flops is not None:
        covered = sum(matmul_flops.values())
        result["profiler_matmuls"] = dict(operators=dict(matmul_flops), covered_flops=covered,
                                          logical_forward_flops=logical_forward_flops,
                                          covered_minus_logical_flops=covered - logical_forward_flops,
                                          scope="aten_forward_matmul_events_with_flops")
    return result


def hybrid_execution(model):
    attention = qsa_execution(model)
    # Optimized selection cannot fall back to _rank. A completed compact
    # call has executed the selected index kernel across the query sequence.
    index = {}
    for layer, route in attention.items():
        attn = model.transformer.h[int(layer)].attn
        index[layer] = ("legacy" if route == "reference" else
                        "triton" if attn.index_backend == "triton" else
                        "tiled" if attn.streaming_topk or attn.index_backend == "tiled" else "legacy")
    return dict(attention=attention, index=index, gdn={
        str(i): b.attn.last_gdn_backend for i, b in enumerate(model.transformer.h)
        if hasattr(b.attn, "last_gdn_backend")})


def package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def configure_training_attention(model, device, requested, batch_size, independent, directory, rank,
                                 *, attention_name=None, dsa_backend=None):
    config = model.config
    path = directory / "attention_preflight" / f"rank{rank}-{uuid4().hex}.json"
    report = dict(
        timestamp=datetime.now(timezone.utc).isoformat(), rank=rank, file=path.name,
        requested=requested, selected=None, device=str(device), dtype=str(model.compute_dtype),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        flash_attn_version=package_version("flash-attn"), kernels_version=package_version("kernels"),
        batch_size=batch_size, sequence_len=config.sequence_len, n_head=config.n_head,
        n_kv_head=config.n_kv_head, head_dim=config.attention_head_dim,
        windows=[list(w) for w in model.window_sizes], independent_documents=independent,
        attention_dropout=config.attention_dropout,
        stage="设备检测", checks=[],
    )
    if attention_name is not None:
        report.update(architecture=attention_name,
                      architecture_status=ATTENTION_STATUS.get(attention_name, "pending_acceptance"))
    if dsa_backend is not None:
        report["dsa"] = dict(backend=dsa_backend, backend_status=DSA_BACKEND_STATUS[dsa_backend])
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    try:
        if config.attention_dropout and not independent and requested in ("fa3", "fa4"):
            report["stage"] = "dropout policy"
            raise ValueError(f"attention_dropout with continuous {requested} requires SDPA or FA2")
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name(device)
        selected = model.configure_attention_backend(
            device, requested, preflight_batch_size=batch_size, report=report, packed=independent,
        )
        if independent and selected == "fa2":
            from nanochat.attention.fa2_train import preflight_packed_fa2
            packed_checks = preflight_packed_fa2(model, device)
            report["checks"].append({"kernel": "flash_attn_varlen_func", "forward_backward_shapes": packed_checks,
                                     "zero_length_offset": True, "document_isolation_checked": True})
        training = ("fa2-varlen" if selected == "fa2" else "sdpa") if independent else selected
        variant = getattr(config, "attention_variant", None)
        if variant in ("moba", "nsa") and device.type == "cuda":
            training = "indexed-triton-or-reference"
        elif variant in (*LINEAR, *BLOCKS):
            training = "torch+sdpa" if variant in LINEAR_HYBRIDS else "torch"
        elif variant == "gdn":
            training = "torch-recurrent"
        attention_layers = [block.attn for block in model.transformer.h]
        report["attention_layers"] = [type(layer).__name__ for layer in attention_layers]
        report["layer_plan"] = [
            dict(query_heads=getattr(layer, "n_head", getattr(layer, "heads", config.n_head)),
                 configured_kv_heads=getattr(layer, "n_kv_head", None),
                 head_dim=getattr(layer, "head_dim", getattr(layer, "dim", None)),
                 full_sequence_requested=getattr(layer, "full_sequence_backend", None),
                 index_reuse=getattr(layer, "reuse", False),
                 index_refresh=getattr(layer, "refresh_threshold", None),
                 selection_budget=getattr(layer, "top_k", getattr(layer, "budget", None)),
                 selection_unit=("key" if hasattr(layer, "top_k") else
                                 "compressed_position" if variant == "csa2" else
                                 "token" if hasattr(layer, "qsa_backend") else None))
            for layer in attention_layers
        ]
        if getattr(config, "qsa_budget", None) is not None:
            report["qsa"] = {key: getattr(config, key) for key in QSA_DEFAULTS}
            report["qsa"]["backend_status"] = QSA_BACKEND_STATUS[config.qsa_attention_backend]
            report["qsa"]["tie_policy"] = config.qsa_tie_policy
            report["qsa"]["prefix_consistency_eligible"] = config.qsa_tie_policy == "stable"
            report["triton_version"] = package_version("triton")
            report["fla_version"] = package_version("fla-core")
            report["gdn_requested"] = getattr(model.transformer.h[0].attn, "full_sequence_backend", None)
            fused = config.qsa_attention_backend == "triton"
            if fused or config.qsa_index_backend == "triton":
                if device.type != "cuda" or not report["triton_version"]:
                    raise ValueError("Triton QSA requires CUDA and Triton")
                if fused and torch.are_deterministic_algorithms_enabled():
                    raise ValueError("Triton QSA training requires non-deterministic FP32 atomics")
            training = "gdn+qsa/" + config.qsa_attention_backend
        report.update(training_backend=training, training_backend_evidence=(
                          "packed_forward_backward" if independent and (selected == "fa2" or any(
                              check.get("kernel") == "packed_sdpa" for check in report["checks"]
                          )) else "configured_path"),
                      status="passed" if report["checks"] else "not_applicable", stage="完成")
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        try:
            save()
        except OSError as write_error:
            raise RuntimeError(f"Attention 预检失败：{error}。报告写入失败：{write_error}") from error
        raise RuntimeError(f"Attention {report['stage']}失败：{error}。报告位置：{path}") from error
    save()
    return report
