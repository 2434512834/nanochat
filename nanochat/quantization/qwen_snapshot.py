"""Standalone Qwen3 RTN snapshot. A trusted manifest digest is required."""

from pathlib import Path
import json
import tempfile
import torch
from .artifact import layout, dump, sha
from .qwen import config, projection_names
from .linear import Packed


def publish(root, model, tok, mode, group, source_hashes):
    from safetensors.torch import save_file

    if (
        mode not in ("fused", "native", "w4", "w8")
        or model.training
        or model.config.model_type != "qwen3"
    ):
        raise ValueError("Expected Qwen3 RTN eval")
    policy = config(mode, group)
    for name in projection_names(model.config):
        op = model.model.get_submodule(name)
        if (
            not isinstance(op, Packed)
            or op.c != policy
            or op.divisor is not None
            or op.gemv
        ):
            raise ValueError("Unexpected packed layout")
    root = Path(root)
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    state = model.state_dict()
    if model.config.tie_word_embeddings:
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise ValueError("Lost tied embeddings")
        del state["lm_head.weight"]
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / "snapshot"
        folder.mkdir()
        model.config.save_pretrained(folder)
        model.generation_config.save_pretrained(folder)
        tok.save_pretrained(folder)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in state.items()},
            folder / "packed.safetensors",
        )
        index = dict(
            schema="qwen3-rtn-v1",
            policy=policy.document(),
            mode=mode,
            group=group,
            source=source_hashes,
            files={p.name: sha(p) for p in folder.iterdir()},
        )
        (folder / "manifest.json").write_bytes(dump(index))
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        folder.rename(root)
    return sha(root / "manifest.json")


def load(root, expected, device="cuda"):
    root = Path(root)
    path = root / "manifest.json"
    if path.is_symlink() or sha(path) != expected:
        raise ValueError("Untrusted snapshot manifest")
    index = json.loads(path.read_bytes())
    if index["schema"] != "qwen3-rtn-v1" or index["mode"] not in (
        "w4",
        "fused",
        "native",
        "w8",
    ):
        raise ValueError("Unknown snapshot")
    files = index["files"]
    if {p.name for p in root.iterdir()} != set(files) | {"manifest.json"} or any(
        Path(name).name != name
        or (root / name).is_symlink()
        or sha(root / name) != digest
        for name, digest in files.items()
    ):
        raise ValueError("Snapshot checksum failed")
    policy = config(index["mode"], index["group"])
    if dump(policy.document()) != dump(index["policy"]):
        raise ValueError("Mismatched quantization policy")
    from transformers import (
        AutoTokenizer,
        Qwen3ForCausalLM,
        Qwen3Config,
        GenerationConfig,
    )
    from safetensors import safe_open

    cfg = Qwen3Config.from_pretrained(root, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16)
        for name in projection_names(cfg):
            layer = model.model.get_submodule(name)
            n, k = layer.weight.shape
            (shape, dt), (scales, st) = layout(policy, n, k)
            op = Packed(
                policy,
                k,
                (torch.empty(shape, dtype=dt), torch.empty(scales, dtype=st), None),
            )
            model.model.set_submodule(name, op)
    template = model.state_dict()
    if cfg.tie_word_embeddings:
        del template["lm_head.weight"]
    with safe_open(str(root / "packed.safetensors"), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(template):
            raise ValueError("Mismatched state")
        for name, t in template.items():
            value = f.get_tensor(name)
            if value.shape != t.shape or value.dtype != t.dtype:
                raise ValueError("Invalid tensor layout: " + name)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("Nonfinite state")
            if name.endswith(".scales") and (value <= 0).any():
                raise ValueError("Invalid scale")
            template[name] = value.to(device)
    if cfg.tie_word_embeddings:
        template["lm_head.weight"] = template["model.embed_tokens.weight"]
    model.load_state_dict(template, assign=True, strict=True)
    model.tie_weights()
    model.model.rotary_emb = type(model.model.rotary_emb)(
        cfg, device=torch.device(device)
    )
    model.generation_config = GenerationConfig.from_pretrained(
        root, local_files_only=True
    )
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, padding_side="left"
    )
    return model.eval().requires_grad_(False), tok
