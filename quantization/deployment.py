"""Export and restore independently deployable TorchAO INT8 GPT weights."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_components import Linear
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.checkpoint_identity import (
    CHECKPOINT_ARTIFACTS_KEY,
    CHECKPOINT_SHA256_KEY,
    TOKENIZER_FINGERPRINT_KEY,
)
from nanochat.runtime.checkpoint_manager import (
    normalize_compiled_model_state_keys,
    validate_checkpoint_model_structure,
)
from nanochat.runtime.checkpoint_metadata import normalize_gpt_config_dict
from nanochat.runtime.checkpoint_storage import (
    load_authenticated_json_artifact,
    load_authenticated_torch_artifact,
    stable_file_sha256,
)
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

SCHEMA = "nanochat.quantized_deployment.v1"
WEIGHTS = "model/model_state.pt"
REPORT = "reports/module_report.json"
TORCHAO_VERSION = "0.15.0"
CONFIG = {"method": "int8_weight_only", "version": 2, "granularity": "per_row"}


def resolve_explicit_device(device):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("INT8 deployment requires an available CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    with torch.cuda.device(index):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"cuda:{index} does not support native BF16")
    return torch.device("cuda", index)


def _backend():
    if torch.__version__.split("+")[0] != "2.9.1" or torch.version.cuda != "12.8":
        raise RuntimeError("INT8 deployment requires PyTorch 2.9.1 with CUDA 12.8")
    try:
        import torchao
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        from torchao.quantization.granularity import PerRow
        from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor
    except ImportError as exc:
        raise RuntimeError("Install the optional quantization extra with the CUDA GPU extra") from exc
    if torchao.__version__.split("+")[0] != TORCHAO_VERSION:
        raise RuntimeError(f"INT8 deployment requires TorchAO {TORCHAO_VERSION}")
    config = Int8WeightOnlyConfig(version=2, granularity=PerRow(), set_inductor_config=False)
    return Int8Tensor, quantize_, config


def _targets(model):
    modules = {}
    for index, block in enumerate(model.transformer.h):
        projections = ("c_qkv",) if block.attn.qkv_fusion else ("c_q", "c_k", "c_v")
        for parent, names in (("attn", (*projections, "c_proj")), ("mlp", ("c_fc", "c_proj"))):
            for name in names:
                module = getattr(getattr(block, parent), name)
                if not isinstance(module, Linear):
                    raise ValueError(f"Expected NanoChat Linear at transformer.h.{index}.{parent}.{name}")
                modules[f"transformer.h.{index}.{parent}.{name}"] = module
    return modules


def _restore(model, state, device):
    model.load_state_dict(state, strict=True, assign=True)
    model.retie_embeddings()
    model.compute_dtype = torch.bfloat16
    config = model.config
    model.cos, model.sin = model._precompute_rotary_embeddings(
        model.rotary_seq_len, config.n_embd // config.n_head, device=device
    )
    return model.requires_grad_(False).eval()


def _validate_state(model, state, int8_type, device):
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Deployment state keys do not match GPT")
    targets = {f"{name}.weight" for name in _targets(model)}
    for key, reference in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != reference.shape:
            raise ValueError(f"Invalid deployment tensor shape or type: {key}")
        if value.dtype != torch.bfloat16 or value.device != device:
            raise ValueError(f"Invalid deployment tensor dtype or device: {key}")
        if key in targets:
            if not isinstance(value, int8_type):
                raise ValueError(f"Expected INT8 tensor: {key}")
            rows, columns = reference.shape
            if (
                value.qdata.dtype != torch.int8
                or value.qdata.shape != reference.shape
                or value.qdata.device != device
                or value.scale.shape != (rows, 1)
                or value.scale.device != device
                or value.scale.dtype != torch.bfloat16
                or not bool((value.scale.isfinite() & (value.scale > 0)).all())
                or list(value.block_size) != [1, columns]
                or value.act_quant_kwargs is not None
            ):
                raise ValueError(f"Invalid per-row INT8 representation: {key}")
        elif type(value) is not torch.Tensor:
            raise ValueError(f"Expected plain BF16 tensor: {key}")
    if model.config.tie_embedding and not torch.equal(state["lm_head.weight"], state["transformer.wte.weight"]):
        raise ValueError("Deployment tied weights disagree")


def _object(path):
    digest, _ = stable_file_sha256(path)
    return load_authenticated_json_artifact(path, digest), digest


def _input(input_dir, device):
    directory = Path(input_dir)
    weights = sorted(directory.glob("model_*.pt"))
    metadata = sorted(directory.glob("meta_*.json"))
    if len(weights) != 1 or len(metadata) != 1:
        raise ValueError("Place exactly one numeric model/meta pair in the input directory")
    match = re.fullmatch(r"model_([0-9]+)\.pt", weights[0].name)
    if match is None or metadata[0].name != f"meta_{match[1]}.json":
        raise ValueError("Model and metadata names must have the same numeric suffix")
    raw, meta_digest = _object(metadata[0])
    step = int(match[1])
    if type(raw.get("step")) is not int or raw["step"] != step:
        raise ValueError("Metadata step does not match the input filenames")
    digest, _ = stable_file_sha256(weights[0])
    declared = []
    if CHECKPOINT_SHA256_KEY in raw:
        declared.append(raw[CHECKPOINT_SHA256_KEY])
    if CHECKPOINT_ARTIFACTS_KEY in raw:
        artifact = raw[CHECKPOINT_ARTIFACTS_KEY]["model"]
        if artifact["filename"] != weights[0].name:
            raise ValueError("Checkpoint artifact filename does not match input")
        declared.append(artifact["sha256"])
    if any(value != digest for value in declared):
        raise ValueError("Input checkpoint SHA256 does not match metadata")
    config = GPTConfig(**normalize_gpt_config_dict(raw["model_config"]))
    tokenizer, _ = load_tokenizer_from_dir(directory / "tokenizer")
    _validate_tokenizer(tokenizer, raw.get(TOKENIZER_FINGERPRINT_KEY), config)
    state = load_authenticated_torch_artifact(weights[0], digest, map_location=device)
    state = normalize_compiled_model_state_keys(state, source=str(weights[0]))
    model = validate_checkpoint_model_structure(state, config, source=str(weights[0]))
    model.load_state_dict(state, strict=True, assign=True)
    model.retie_embeddings()
    del state
    model.compute_dtype = torch.bfloat16
    model.cos, model.sin = model._precompute_rotary_embeddings(
        model.rotary_seq_len, config.n_embd // config.n_head, device=device
    )
    model.optimize_for_inference(dtype=torch.bfloat16)
    provenance = {
        "resolved_step": step,
        "checkpoint_sha256": digest,
        "metadata_sha256": meta_digest,
        "legacy": not declared,
    }
    return model, tokenizer, provenance


def _validate_tokenizer(tokenizer, fingerprint, config):
    if not fingerprint or tokenizer.semantic_fingerprint != fingerprint:
        raise ValueError("Tokenizer semantic fingerprint does not match model metadata")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match GPTConfig")


def _record(path):
    digest, stat = stable_file_sha256(path)
    return {"sha256": digest, "size_bytes": stat[2]}


def _package_files(root):
    files = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlinks are forbidden in deployment packages: {path}")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError(f"Unsupported deployment package entry: {path}")
    return files


def inspect_package(package_dir):
    root = Path(package_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Invalid deployment package directory: {root}")
    files = _package_files(root)
    manifest, digest = _object(root / "manifest.json")
    if manifest.get("schema") != SCHEMA or manifest.get("quantization") != CONFIG:
        raise ValueError("Unsupported deployment schema or quantization configuration")
    if (root / "manifest.sha256").read_text(encoding="ascii").strip() != digest:
        raise ValueError("Deployment manifest SHA256 mismatch")
    records = manifest["artifacts"]
    if set(records) != files - {"manifest.json", "manifest.sha256"}:
        raise ValueError("Deployment manifest does not describe exactly the package files")
    if not {WEIGHTS, REPORT} <= files or not any(name.startswith("tokenizer/") for name in files):
        raise ValueError("Deployment package is missing model, tokenizer or report files")
    if any(name not in {WEIGHTS, REPORT} and not name.startswith("tokenizer/") for name in records):
        raise ValueError("Unexpected deployment artifact path")
    for name, expected in records.items():
        if _record(root / name) != expected:
            raise ValueError(f"Deployment artifact integrity mismatch: {name}")
    return manifest, digest


def load_quantized_deployment(package_dir, device):
    root = Path(package_dir)
    manifest, digest = inspect_package(root)
    if manifest["compute_dtype"] != "bfloat16" or manifest["torchao_version"] != TORCHAO_VERSION:
        raise ValueError("Unsupported deployment dtype or TorchAO version")
    device = resolve_explicit_device(device)
    int8_type, _, _ = _backend()
    config = GPTConfig(**manifest["model_config"])
    tokenizer, _ = load_tokenizer_from_dir(root / "tokenizer")
    _validate_tokenizer(tokenizer, manifest[TOKENIZER_FINGERPRINT_KEY], config)
    with torch.device("meta"):
        model = GPT(config)
    if manifest["modules"] != list(_targets(model)):
        raise ValueError("Deployment quantized modules do not match GPT architecture")
    state = load_authenticated_torch_artifact(
        root / WEIGHTS, manifest["artifacts"][WEIGHTS]["sha256"], map_location=device
    )
    _validate_state(model, state, int8_type, device)
    metadata = {
        **manifest["source_checkpoint"],
        TOKENIZER_FINGERPRINT_KEY: tokenizer.semantic_fingerprint,
        "deployment_artifact_sha256": digest,
        "model_config": manifest["model_config"],
    }
    return _restore(model, state, device), tokenizer, metadata


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _publish(staged, output):
    # Linux renameat2 makes the no-overwrite requirement atomic even for parallel exports.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staged), -100, os.fsencode(output), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), os.fspath(output))


@torch.no_grad()
def export_int8(input_dir, output_dir, device="cuda"):
    device = resolve_explicit_device(device)
    int8_type, quantize, config = _backend()
    model, tokenizer, provenance = _input(input_dir, device)
    source = Path(input_dir).resolve()
    output = (
        Path(output_dir) if output_dir is not None
        else Path(__file__).resolve().parent / "output"
        / f"int8-step-{provenance['resolved_step']}-{provenance['checkpoint_sha256'][7:19]}"
    ).resolve()
    if output == source or source in output.parents:
        raise ValueError("Output must be outside the input directory")
    if output.exists():
        raise FileExistsError(output)
    targets = _targets(model)
    # parameters() deduplicates the shared Embedding/LM Head Parameter.
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    bf16_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    embedding = model.transformer.wte.weight
    head = model.lm_head.weight
    embedding_bytes = embedding.numel() * embedding.element_size()
    lm_head_unique_bytes = 0 if head is embedding else head.numel() * head.element_size()
    del embedding, head
    before = {name: module.weight.numel() * module.weight.element_size() for name, module in targets.items()}
    quantize(model, config, filter_fn=lambda module, name: name in before and isinstance(module, Linear))
    state = model.state_dict()
    _validate_state(model, state, int8_type, device)
    reports = []
    for name, module in model.named_modules():
        if isinstance(module, Linear):
            weight = module.weight
            reports.append({
                "module": name,
                "shape": list(weight.shape),
                "parameters": weight.numel(),
                "quantized": name in targets,
                "skip_reason": None if name in targets else "outside Transformer projection allowlist",
                "before_bytes": before.get(name, weight.numel() * weight.element_size()),
                "after_bytes": (
                    weight.qdata.numel() * weight.qdata.element_size()
                    + weight.scale.numel() * weight.scale.element_size()
                    if name in targets else weight.numel() * weight.element_size()
                ),
            })
    selected = [entry for entry in reports if entry["quantized"]]
    int8_parameters = sum(entry["parameters"] for entry in selected)
    selected_before = sum(entry["before_bytes"] for entry in selected)
    selected_after = sum(entry["after_bytes"] for entry in selected)
    int8_model_bytes = bf16_bytes - selected_before + selected_after
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        staged = Path(scratch) / "package"
        (staged / "model").mkdir(parents=True)
        (staged / "reports").mkdir()
        torch.save(state, staged / WEIGHTS)
        token_destination = staged / "tokenizer"
        token_destination.mkdir()
        for name in tokenizer.sidecar_identity["files"]:
            source_file = Path(tokenizer.artifact_dir) / name
            reference = _record(source_file)
            shutil.copyfile(source_file, token_destination / name)
            if _record(token_destination / name) != reference:
                raise ValueError(f"Tokenizer sidecar changed during copy: {name}")
        copied, _ = load_tokenizer_from_dir(token_destination)
        _validate_tokenizer(copied, tokenizer.semantic_fingerprint, model.config)
        if copied.sidecar_identity["files"].keys() != tokenizer.sidecar_identity["files"].keys():
            raise ValueError("Copied tokenizer sidecar set differs from the input")
        _write_json(staged / REPORT, {
            "linear_modules": reports,
            "linear_count": len(reports),
            "selected_count": len(selected),
            "selected_parameters": int8_parameters,
            "selected_before_bytes": selected_before,
            "selected_after_bytes": selected_after,
            "model": {
                "total_parameters": total_parameters,
                "int8_parameters": int8_parameters,
                "bf16_parameters": total_parameters - int8_parameters,
                "embedding_weight_bytes": embedding_bytes,
                "lm_head_unique_weight_bytes": lm_head_unique_bytes,
                "bf16_parameter_bytes": bf16_bytes,
                "quantized_parameter_bytes_including_scales": int8_model_bytes,
                "parameter_bytes_reduction_fraction": 1 - int8_model_bytes / bf16_bytes,
                "serialized_model_bytes": (staged / WEIGHTS).stat().st_size,
            },
        })
        manifest = {
            "schema": SCHEMA,
            "source_checkpoint": provenance,
            "model_config": asdict(model.config),
            "compute_dtype": "bfloat16",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device),
            "torchao_version": TORCHAO_VERSION,
            TOKENIZER_FINGERPRINT_KEY: tokenizer.semantic_fingerprint,
            "quantization": CONFIG,
            "modules": list(targets),
            "artifacts": {name: _record(staged / name) for name in _package_files(staged)},
        }
        _write_json(staged / "manifest.json", manifest)
        digest, _ = stable_file_sha256(staged / "manifest.json")
        (staged / "manifest.sha256").write_text(digest + "\n", encoding="ascii")
        del state, model, targets, module, weight
        torch.cuda.empty_cache()
        base_dir = Path(scratch) / "empty-base"
        base_dir.mkdir()
        try:
            subprocess.run(
                [sys.executable, "-m", "quantization", "--validate-package", str(staged), "--device", str(device)],
                env={**os.environ, "NANOCHAT_BASE_DIR": str(base_dir)},
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Fresh-process deployment validation failed (exit {exc.returncode})") from exc
        _publish(staged, output)
    return output
