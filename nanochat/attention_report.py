"""Persist each rank's attention selection and probe, including failed launches."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from uuid import uuid4

import torch

from nanochat.attention.config import BLOCKS, LINEAR, LINEAR_HYBRIDS, QSA_DEFAULTS


def qsa_execution(model):
    """Only include paths observed on completed attention calls."""
    return {str(i): block.attn.last_qsa_backend for i, block in enumerate(model.transformer.h)
            if getattr(block.attn, "last_qsa_backend", None) is not None}


def hybrid_execution(model):
    attention = qsa_execution(model)
    # Optimized selection cannot fall back to _rank. A completed compact
    # call has executed the selected index kernel on each query tile.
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


def configure_training_attention(model, device, requested, batch_size, independent, directory, rank):
    config = model.config
    path = directory / "attention_preflight" / f"rank{rank}-{uuid4().hex}.json"
    report = dict(
        timestamp=datetime.now(timezone.utc).isoformat(), rank=rank, file=path.name,
        requested=requested, selected=None, device=str(device), dtype=str(model.cos.dtype),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        flash_attn_version=package_version("flash-attn"), kernels_version=package_version("kernels"),
        batch_size=batch_size, sequence_len=config.sequence_len, n_head=config.n_head,
        n_kv_head=config.n_kv_head, head_dim=config.attention_head_dim,
        windows=[list(w) for w in model.window_sizes], independent_documents=independent,
        stage="设备检测", checks=[],
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    try:
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name(device)
        selected = model.configure_attention_backend(
            device, requested, preflight_batch_size=batch_size, report=report,
        )
        training = ("fa2-varlen" if selected == "fa2" else "sdpa") if independent else selected
        variant = getattr(config, "attention_variant", None)
        if variant in (*LINEAR, *BLOCKS):
            training = "torch+sdpa" if variant in LINEAR_HYBRIDS else "torch"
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
            report["triton_version"] = package_version("triton")
            report["fla_version"] = package_version("fla-core")
            report["gdn_requested"] = getattr(model.transformer.h[0].attn, "full_sequence_backend", None)
            if config.qsa_attention_backend == "flashinfer":
                raise ValueError("FlashInfer QSA is inference only")
            fused = config.qsa_attention_backend.startswith("triton")
            if fused or config.qsa_index_backend == "triton":
                if device.type != "cuda" or not report["triton_version"]:
                    raise ValueError("Triton QSA requires CUDA and Triton")
                if fused and torch.are_deterministic_algorithms_enabled():
                    raise ValueError("Triton QSA training requires non-deterministic FP32 atomics")
            training = "gdn+qsa/" + config.qsa_attention_backend
        report.update(training_backend=training,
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
