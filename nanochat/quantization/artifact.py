"""Versioned pickle-free packed GPT export. The caller owns the destination's trust."""

from pathlib import Path
import hashlib
import json
import re
import tempfile
import torch
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer
from nanochat.chat_protocol import checkpoint_chat_protocol
from nanochat.context_policy import resolve_context_policy
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.training_routes.admission import parse_training_row
from . import QuantizationConfig
from .linear import Packed, selection


def dump(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def layout(c, n, k):
    if c.weight_dtype == "mx_fp4":
        return ((n, (k + 31) // 32, 16), torch.uint8), (
            (n, (k + 31) // 32, 1),
            torch.uint8,
        )
    width = {"block": 32, "channel": k, "group": c.group_size, "tensor": k}[
        c.granularity
    ]
    scales = (
        (1, 1, 1) if c.granularity == "tensor" else (n, (k + width - 1) // width, 1)
    )
    codes = (n, (k + 1) // 2 if c.weight_dtype in ("int4", "nf4") else k)
    return (
        codes,
        torch.int8 if c.weight_dtype == "int8" and c.symmetric else torch.uint8,
    ), (scales, torch.float32)


def validate_evaluation_binding(binding):
    digests = {"development_sha256", "final_sha256"}
    if (not isinstance(binding, dict) or set(binding) != digests | {"normalization_version"}
            or not all(isinstance(binding[key], str) and re.fullmatch(r"[0-9a-f]{64}", binding[key])
                       for key in digests)
            or not isinstance(binding["normalization_version"], str)
            or not binding["normalization_version"]):
        raise ValueError("Invalid artifact evaluation binding")


def publish(dest, model, tok, meta, c, report, calibration=None, *, evaluation_binding=None):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if calibration is not None:
        validate_evaluation_binding(evaluation_binding)
    elif evaluation_binding is not None or c.method in ("gptq", "awq", "smoothquant"):
        raise ValueError("Missing artifact calibration provenance")
    source_policy = resolve_context_policy(model.config, meta)
    active_policy = getattr(model, "context_policy", source_policy)
    # Validation attached to the source weights does not attest the packed model.
    context_policy = {
        "train_context_len": source_policy.train_context_len,
        "runtime_max_len": min(source_policy.train_context_len, source_policy.runtime_max_len,
                               active_policy.runtime_max_len),
    }
    protocol = checkpoint_chat_protocol(meta)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "packed"
        path.mkdir()
        (path / "tokenizer.json").write_bytes(tok.to_snapshot_bytes())
        (path / "model_config.json").write_bytes(dump(bind_model_config(model.config)))
        (path / "quantization_config.json").write_bytes(dump(c.document()))
        (path / "report.json").write_bytes(
            dump(dict(layers=report, calibration=calibration))
        )
        catalog = {}
        with (path / "packed_weights.bin").open("xb") as f:
            for name, t in model.state_dict().items():
                catalog[name] = dict(
                    offset=f.tell(),
                    shape=list(t.shape),
                    dtype=str(t.dtype).split(".")[-1],
                )
                f.write(
                    t.detach().reshape(-1).cpu().contiguous().view(torch.uint8).numpy()
                )
        (path / "index.json").write_bytes(dump(catalog))
        hashes = {f.name: sha(f) for f in path.iterdir()}
        if hashes["tokenizer.json"] != meta["tokenizer"]["sha256"]:
            raise ValueError("Tokenizer changed")
        data = dict(
            format_version=2,
            source_checkpoint_id=meta["checkpoint_id"],
            source_model_sha256=next(
                v["sha256"]
                for v in meta["checkpoint_manifest"]["files"]
                if v["path"].startswith("model_")
            ),
            tokenizer=meta["tokenizer"],
            quantized_modules=sorted(report),
            files=hashes,
            calibration_sha256=calibration["sha256"] if calibration else None,
            config=c.document(),
            context_policy=context_policy,
            chat_protocol=protocol,
        )
        if evaluation_binding is not None:
            data["evaluation_binding"] = evaluation_binding
        (path / "manifest.json").write_bytes(dump(data))
        if dest.exists():
            raise FileExistsError(dest)
        path.rename(dest)
    return sha(dest / "manifest.json")


def load(directory, device="cpu", expected=None, *, return_manifest=False):
    path = Path(directory)

    def read(name):
        return parse_training_row((path / name).read_bytes())

    manifest_bytes = (path / "manifest.json").read_bytes()
    if expected and hashlib.sha256(manifest_bytes).hexdigest() != expected:
        raise ValueError("Manifest mismatch")
    manifest = parse_training_row(manifest_bytes)
    names = {
        "model_config.json",
        "quantization_config.json",
        "report.json",
        "tokenizer.json",
        "index.json",
        "packed_weights.bin",
    }
    version = manifest.get("format_version")
    if (
        type(version) is not int or version not in (1, 2)
        or set(manifest["files"]) != names
        or {p.name for p in path.iterdir()} != names | {"manifest.json"}
        or any(p.is_symlink() for p in path.iterdir())
        or any(sha(path / f) != manifest["files"][f] for f in names)
    ):
        raise ValueError("Artifact file or digest mismatch")
    cfg = read("quantization_config.json")
    c = QuantizationConfig(**cfg)
    if cfg != manifest["config"] or c.qat_enabled or not c.enabled:
        raise ValueError("Invalid inference config")
    if "evaluation_binding" in manifest:
        validate_evaluation_binding(manifest["evaluation_binding"])
    config = parse_model_config(read("model_config.json"), require_digest=True)
    if version == 2:
        policy = manifest.get("context_policy")
        if (not isinstance(policy, dict) or set(policy) != {"train_context_len", "runtime_max_len"}
                or "chat_protocol" not in manifest):
            raise ValueError("Invalid artifact inference policy")
        context_policy = resolve_context_policy(config, {"context_policy": policy,
                                                          "checkpoint_id": manifest["source_checkpoint_id"]})
        protocol = manifest["chat_protocol"]
        if protocol is not None:
            checkpoint_chat_protocol({"chat_protocol": protocol})
    else:
        if "context_policy" in manifest or "chat_protocol" in manifest:
            raise ValueError("Legacy artifact contains unsupported inference policy fields")
        context_policy = resolve_context_policy(config)
        protocol = None
    if config.compute_dtype != c.compute_dtype:
        raise ValueError("Compute dtype mismatch")
    if manifest["tokenizer"]["sha256"] != manifest["files"]["tokenizer.json"]:
        raise ValueError("Tokenizer mismatch")
    tok = RustBPETokenizer.from_snapshot_bytes(
        (path / "tokenizer.json").read_bytes(),
        versions=manifest["tokenizer"]["versions"],
        expected_vocab_size=config.vocab_size,
    )
    if protocol is not None:
        tok.chat_protocol_version = protocol["version"]
    device = torch.device(device)
    from nanochat.common import resolve_precision_policy, apply_precision_policy

    apply_precision_policy(resolve_precision_policy(device, c.compute_dtype))
    with torch.device("meta"):
        model = GPT(config)
        chosen = selection(model, c)
        if sorted(chosen) != manifest["quantized_modules"]:
            raise ValueError("Module set mismatch")
        for name, policy in chosen.items():
            n, k = model.get_submodule(name).weight.shape
            (shape, dt), (sizes, st) = layout(policy, n, k)
            data = (
                torch.empty(shape, dtype=dt),
                torch.empty(sizes, dtype=st),
                None if policy.symmetric else torch.empty(sizes, dtype=torch.uint8),
            )
            factor = torch.empty(k) if c.method in ("awq", "smoothquant") else None
            model.set_submodule(
                name, Packed(policy, k, data, factor, name == "transformer.wte")
            )
    index = read("index.json")
    template = model.state_dict()
    if index.keys() != template.keys():
        raise ValueError("Invalid tensor names")
    with (path / "packed_weights.bin").open("rb") as f:
        for name, t in template.items():
            record = index[name]
            if record["shape"] != list(t.shape) or record["offset"] != f.tell():
                raise ValueError("Invalid tensor layout")
            dt = getattr(torch, record["dtype"], None)
            if dt != t.dtype and not (
                t.is_floating_point()
                and dt in (torch.float32, torch.bfloat16, torch.float16)
                and name.endswith(".weight")
            ):
                raise ValueError("Invalid tensor dtype")
            size = t.numel() * dt.itemsize
            if size > (path / "packed_weights.bin").stat().st_size - f.tell():
                raise ValueError("Truncated tensor")
            buf = bytearray(size)
            if f.readinto(buf) != size:
                raise ValueError("Short read")
            tensor = (
                torch.frombuffer(buf, dtype=dt).reshape(t.shape)
                if size
                else torch.empty(t.shape, dtype=dt)
            )
            if tensor.is_floating_point() and not tensor.isfinite().all():
                raise ValueError("Nonfinite tensor")
            if name.endswith((".scales", ".divisor")) and (
                (tensor == 255).any() if dt == torch.uint8 else (tensor <= 0).any()
            ):
                raise ValueError("Invalid scale")
            # Codes are stored as bytes. isfinite() on their storage dtype
            # cannot detect reserved FP8 encodings or invalid affine INT4 zeros.
            if name.endswith((".codes", ".zeros")):
                module, field = name.rsplit(".", 1)
                policy = chosen[module]
                if (
                    field == "zeros"
                    and policy.weight_dtype == "int4"
                    and (tensor > 15).any()
                ):
                    raise ValueError("Invalid INT4 zero point")
                if field == "codes" and policy.weight_dtype in ("e4m3", "e5m2"):
                    from .codec import FP8

                    if (
                        not tensor.view(FP8[policy.weight_dtype])
                        .float()
                        .isfinite()
                        .all()
                    ):
                        raise ValueError("Nonfinite FP8 code")
            template[name] = tensor.to(device)
        if f.read(1):
            raise ValueError("Trailing payload")
    model.load_state_dict(template, strict=True, assign=True)
    model.init_rotary_embeddings()
    model.configure_attention_backend(device, "sdpa")
    model.context_policy = context_policy
    loaded = model.eval().requires_grad_(False), tok, c
    return (*loaded, manifest) if return_manifest else loaded
