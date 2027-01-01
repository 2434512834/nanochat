"""Explicit local prerequisites. This never starts training or downloads data."""
import importlib.metadata
from importlib import import_module
import os
import platform
import shutil
import sys

from .generation import DTYPES, selection
from .reports import PROFILES, read, sha256

GIB = 1 << 30


def inspect_hardware(ctx):
    import torch
    from nanochat.common import resolve_precision_policy
    profile = read(PROFILES)["hardware"][ctx.profile]
    result = dict(cpu=platform.processor(), torch=str(torch.__version__),
                  cuda_runtime=torch.version.cuda, device=ctx.device, python=platform.python_version())
    if ctx.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. CPU fallback prohibited")
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        if (profile["name"].lower() not in name.lower()
                or not 0.9 <= total / GIB / profile["vram_gib"] <= 1.1):
            raise RuntimeError(f"Device {name} ({total / GIB:.2f} GiB) does not match {ctx.profile}")
        if free < ctx.vram_gib * GIB:
            raise RuntimeError(f"Only {free / GIB:.2f} GiB free, requested {ctx.vram_gib} GiB")
        torch.cuda.set_per_process_memory_fraction(ctx.vram_gib * GIB / total, 0)
        result.update(gpu=name, total_vram_bytes=total, free_vram_bytes=free,
                      allocator_cap_gib=ctx.vram_gib, capability=list(torch.cuda.get_device_capability(0)))
    resolve_precision_policy(ctx.device, DTYPES[ctx.dtype])
    return result


def check_dataset(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.dataset import get_parquet_paths
    from pathlib import Path

    result = {}
    seen = set()
    for split in ("train", "val"):
        rows = 0
        shards = {}
        for filename in get_parquet_paths(split, directory):
            file = Path(filename)
            table = pq.ParquetFile(file)
            schema = table.schema_arrow
            if (schema.names.count("text") != 1 or not table.metadata.num_rows
                    or not (pa.types.is_string(schema.field("text").type)
                            or pa.types.is_large_string(schema.field("text").type))):
                raise ValueError(f"Empty or invalid text shard {file}")
            rows += table.metadata.num_rows
            checksum = sha256(file)
            if checksum in seen:
                raise ValueError(f"Duplicate shard bytes: {file}")
            seen.add(checksum)
            shards[str(file)] = checksum
        result[split] = dict(rows=rows, shards=shards)
    return result


def check_resources(ctx):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Run validation once outside torchrun")
    free = shutil.disk_usage(ctx.output).free
    if free < ctx.disk_gib * GIB:
        raise RuntimeError(f"Free disk {free / GIB:.2f} GiB below --disk-gib {ctx.disk_gib}")
    if ctx.estimate_seconds and ctx.estimate_seconds > ctx.timeout:
        raise RuntimeError("Estimated runtime exceeds per-module timeout")
    return {"free_disk_bytes": free, "required_disk_gib": ctx.disk_gib,
            "timeout_seconds": ctx.timeout, "estimated_seconds": ctx.estimate_seconds}


def run(ctx):
    import ast
    from .reports import ROOT
    # Read the current dependency list on Python 3.10 too.
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            tomllib = None
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib:
        metadata = tomllib.loads(project)["project"]
        deps = metadata["dependencies"]
        requires_python = metadata["requires-python"]
    else:
        body = project.split("dependencies = [", 1)[1].split("]", 1)[0]
        deps = ast.literal_eval("[" + body + "]")
        requires_python = ast.literal_eval(project.split("requires-python = ", 1)[1].splitlines()[0])
    issues, checks = [], {}
    python_version = ".".join(map(str, sys.version_info[:3]))
    if not SpecifierSet(requires_python).contains(python_version) or sys.platform != "linux":
        issues.append(f"Python {requires_python} on Linux/WSL required")
    for spec in [*deps, "pytest>=8.0.0"]:
        req = Requirement(spec)
        try:
            version = importlib.metadata.version(req.name)
            checks[req.name] = version
            if not req.specifier.contains(version):
                issues.append(f"{spec} required, installed {version}")
        except importlib.metadata.PackageNotFoundError:
            issues.append(f"Missing {spec}")
            continue
        # Installed metadata can survive a partial or --no-deps installation.
        # Probe imports in the isolated validation worker before starting BASE.
        try:
            module = "yaml" if req.name.lower() == "pyyaml" else req.name.replace("-", "_")
            import_module(module)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
            issues.append(f"Cannot import {req.name} {version}: {type(error).__name__}: {error}")
    result = {"dependencies": checks, "issues": issues, "metrics": {}}

    def inspect_item(label, fn):
        try:
            result[label] = fn()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            issues.append(f"{label}: {error}")

    def weights():
        from nanochat.checkpoint_manager import export_checkpoint_model_config
        selected = export_checkpoint_model_config(*selection(ctx.checkpoint))
        if not selected.get("source_checkpoint_id") or not selected.get("source_model_config_verified"):
            raise ValueError("missing verified checkpoint identity")
        return selected

    def tokenizer():
        from nanochat.tokenizer import RustBPETokenizer
        from nanochat.checkpoint_manager import tokenizer_sha256
        expected = None
        if ctx.checkpoint:
            directory, step = selection(ctx.checkpoint)
            expected = read(directory / f"meta_{step:06d}.json")["tokenizer"]["sha256"]
        tok = RustBPETokenizer.from_directory(ctx.tokenizer, expected_sha256=expected)
        return dict(sha256=tokenizer_sha256(tok), vocab_size=tok.get_vocab_size())

    inspect_item("resources", lambda: check_resources(ctx))
    inspect_item("hardware", lambda: inspect_hardware(ctx))
    if ctx.dataset:
        inspect_item("dataset", lambda: check_dataset(ctx.dataset))
    if ctx.checkpoint:
        inspect_item("model", weights)
    if ctx.tokenizer:
        inspect_item("tokenizer", tokenizer)
    if ctx.formal:
        if not ctx.dataset or not ctx.tokenizer:
            issues.append("Formal BASE preflight requires --dataset and --tokenizer")
        if not ctx.estimate_seconds:
            issues.append("Provide --estimate-seconds based on the same hardware and training recipe")
    result["metrics"]["issues"] = len(issues)
    return dict(status="BLOCKED" if issues else "PASS", reason=" | ".join(issues), **result)
