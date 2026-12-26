"""Persist each rank's attention selection and probe, including failed launches."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from uuid import uuid4

import torch

from nanochat.attention.config import BLOCKS, LINEAR, LINEAR_HYBRIDS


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
        if variant is not None:
            report["attention_layers"] = [type(block.attn).__name__ for block in model.transformer.h]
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
