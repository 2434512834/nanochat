"""Publish an authenticated QKV layout conversion in a new checkpoint directory."""

import argparse
import copy
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from nanochat.fingerprints import canonical_json_sha256
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_adamw_optimizer, optimizer_parameter_names
from nanochat.report_artifacts import publish_new_directory
from nanochat.runtime.checkpoint_identity import CHECKPOINT_ARTIFACTS_KEY, CHECKPOINT_SHA256_KEY
from nanochat.runtime.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.runtime.checkpoint_metadata import (
    serialize_gpt_config,
    validate_model_config_compatibility,
)
from nanochat.runtime.training_contract import validate_training_contract_integrity

LAYOUT_VERSION = "nanochat.qkv_layout_transition.v1"
MOMENT_FIELDS = {"exp_avg", "exp_avg_sq"}


def qkv_groups(config):
    head_dim = config.n_embd // config.n_head
    sizes = (config.n_head * head_dim, config.n_kv_head * head_dim, config.n_kv_head * head_dim)
    for layer in range(config.n_layer):
        prefix = f"transformer.h.{layer}.attn.c_"
        for suffix in ("weight", "bias"):
            yield (
                prefix + f"qkv.{suffix}", tuple(prefix + f"{part}.{suffix}" for part in "qkv"), sizes,
            )


def convert_tensors(state, config, *, fused):
    """Transform only projection rows. GQA uses distinct Q and KV widths."""
    converted = dict(state)
    for joint, parts, sizes in qkv_groups(config):
        if not any(name in state for name in (joint, *parts)):
            if joint.endswith(".bias"):
                continue  # Current GPT projections are bias-free.
            raise ValueError(f"missing QKV projection: {joint}")
        if fused:
            if joint in state or any(part not in state for part in parts):
                raise ValueError(f"incomplete or mixed split QKV layout: {joint}")
            pieces = [converted.pop(part) for part in parts]
            if any(piece.shape[0] != size or piece.shape[1:] != pieces[0].shape[1:]
                   or piece.dtype != pieces[0].dtype for piece, size in zip(pieces, sizes, strict=True)):
                raise ValueError(f"incompatible QKV projection shapes or dtypes: {joint}")
            converted[joint] = torch.cat(pieces, dim=0)
        else:
            if joint not in state or any(part in state for part in parts):
                raise ValueError(f"incomplete or mixed fused QKV layout: {joint}")
            tensor = converted.pop(joint)
            if tensor.shape[0] != sum(sizes):
                raise ValueError(f"invalid fused projection size: {joint}")
            converted.update((name, piece.clone()) for name, piece in
                             zip(parts, tensor.split(sizes, dim=0), strict=True))
    return converted


def _named_states(optimizer_data, names, model_state, checkpoint_step):
    groups = optimizer_data["param_groups"]
    if not groups or len(groups) != len(names) or any(group.get("kind") != "adamw" for group in groups):
        raise ValueError("QKV state migration requires standard BASE AdamW optimizer groups")
    if any(len(group["params"]) != len(group_names) for group, group_names in zip(groups, names, strict=True)):
        raise ValueError("optimizer parameter name manifest does not match group lengths")
    ids = [slot for group in groups for slot in group["params"]]
    flat_names = [name for group_names in names for name in group_names]
    if len(set(ids)) != len(ids) or len(set(flat_names)) != len(flat_names):
        raise ValueError("optimizer parameter name manifest does not match the serialized slots")
    if any(name not in model_state for name in flat_names):
        raise ValueError("optimizer manifest references unknown model parameters")
    raw = optimizer_data["state"]
    if set(raw) - set(ids):
        raise ValueError("optimizer state contains slots outside the parameter manifest")
    named = {name: raw[index] for index, name in zip(ids, flat_names, strict=True) if index in raw}
    if len({bool(group.get("amsgrad")) for group in groups}) != 1:
        raise ValueError("QKV migration requires one AdamW moment layout across groups")
    moment_fields = MOMENT_FIELDS | ({"max_exp_avg_sq"} if groups[0].get("amsgrad") else set())
    for name, slot in named.items():
        if set(slot) != moment_fields | {"step"}:
            raise ValueError(f"unsupported AdamW state fields: {name}")
        step = slot["step"]
        step_value = step.item() if isinstance(step, torch.Tensor) and step.ndim == 0 else None
        if step_value is None or not 0 <= step_value <= checkpoint_step or int(step_value) != step_value:
            raise ValueError(f"invalid AdamW step counter: {name}")
        for field in moment_fields:
            tensor = slot[field]
            if not isinstance(tensor, torch.Tensor) or tensor.shape != model_state[name].shape:
                raise ValueError(f"invalid AdamW {field} shape: {name}")
    return groups, named, moment_fields


def _adamw_for_layout(model, source_groups):
    group_weight_decay = {group["decay_group"]: group["weight_decay"]
                          for group in source_groups if "decay_group" in group}
    if len(source_groups) > 1 and len(group_weight_decay) != len(source_groups):
        raise ValueError("AdamW decay group labels must be present and unique")
    return build_adamw_optimizer(model, lr=source_groups[0]["initial_lr"], group_weight_decay=group_weight_decay)


def migrate_adamw_state(optimizer_data, names, source_weights, source_config, target_model, *, step):
    groups, states, moment_fields = _named_states(optimizer_data, names, source_weights, step)
    # Rebuild the destination parameter order from the runtime builder, then
    # map through the saved names. Raw PyTorch ids are local to the source.
    optimizer = _adamw_for_layout(target_model, groups)
    target_names = optimizer_parameter_names(target_model, optimizer)
    destinations = optimizer.state_dict()["param_groups"]
    if [group.get("decay_group") for group in groups] != [group.get("decay_group") for group in destinations]:
        raise ValueError("AdamW decay groups differ across QKV layouts")
    fused = target_model.config.qkv_fusion
    for joint, parts, sizes in qkv_groups(source_config):
        if fused:
            present = [part in states for part in parts]
            if not any(present):
                continue
            if not all(present):
                raise ValueError(f"partially initialized AdamW QKV state: {joint}")
            reference = states[parts[0]]["step"]
            if any(slot["step"].dtype != reference.dtype or not torch.equal(slot["step"], reference)
                   for slot in (states[part] for part in parts[1:])):
                raise ValueError(f"cannot merge QKV AdamW slots with different step counters: {joint}")
            if any(len({states[part][key].dtype for part in parts}) != 1 for key in moment_fields):
                raise ValueError(f"cannot merge QKV AdamW slots with different dtypes: {joint}")
            states[joint] = {
                **{key: torch.cat([states[part][key] for part in parts]) for key in moment_fields},
                "step": reference.clone(),
            }
            for part in parts:
                del states[part]
        elif joint in states:
            original = states.pop(joint)
            slots = {key: original[key].split(sizes) for key in moment_fields}
            for index, part in enumerate(parts):
                states[part] = {**{key: values[index].clone() for key, values in slots.items()},
                                "step": original["step"].clone()}
    if not set(states) <= {name for group_names in target_names for name in group_names}:
        raise ValueError("converted AdamW state is inconsistent with the destination model")
    remapped = {
        slot: states[name]
        for group, names in zip(destinations, target_names, strict=True)
        for slot, name in zip(group["params"], names, strict=True)
        if name in states
    }
    migrated_groups = [{**source, "params": target["params"]}
                       for source, target in zip(groups, destinations, strict=True)]
    return {"state": remapped, "param_groups": migrated_groups}, target_names


def migrate(source, output, step, *, fused, with_adamw_state=False):
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink() or source in output.resolve().parents:
        raise ValueError("output must be a new directory outside the source checkpoint")
    weights, optimizer, meta = load_checkpoint(source, step, "cpu", load_optimizer=with_adamw_state)
    config = GPTConfig(**meta["model_config"]).validate()
    if config.qkv_fusion == fused:
        raise ValueError("source already uses the requested QKV layout")
    target_config = replace(config, qkv_fusion=fused)
    with torch.device("meta"):
        original = GPT(config)
        target_model = GPT(target_config)
    original.load_state_dict(weights, strict=True, assign=True)
    original.retie_embeddings()
    converted = convert_tensors(weights, config, fused=fused)
    target_model.load_state_dict(converted, strict=True, assign=True)
    target_model.retie_embeddings()

    source_identity = {"source": "base", "model_tag": source.name, "step": step,
                       CHECKPOINT_SHA256_KEY: meta[CHECKPOINT_SHA256_KEY]}
    layout = {"schema": LAYOUT_VERSION, "source": "fused" if config.qkv_fusion else "split",
              "destination": "fused" if fused else "split"}
    new_config = serialize_gpt_config(target_config)
    if with_adamw_state:
        names = meta.get("adamw_parameter_names")
        if meta.get("phase") != "base_train" or meta.get("optimizer_impl") != "adamw" or not names:
            raise ValueError("state migration requires a BASE AdamW checkpoint with an authenticated parameter name manifest")
        contract = copy.deepcopy(validate_training_contract_integrity(meta["training_contract"]))
        runtime = contract["runtime"]
        if runtime.get("world_size") != 1 or runtime.get("distributed_backend") == "fsdp2":
            raise ValueError("state migration requires a single-rank non-FSDP2 BASE checkpoint")
        validate_model_config_compatibility(runtime["model_config"], config, "source training contract")
        source_optimizer = _adamw_for_layout(original, optimizer["param_groups"])
        if names != optimizer_parameter_names(original, source_optimizer):
            raise ValueError("AdamW name manifest disagrees with the source model parameter order")
        converted_optimizer, converted_names = migrate_adamw_state(
            optimizer, names, weights, config, target_model, step=step,
        )
        runtime["model_config"]["qkv_fusion"] = fused
        contract.pop("fingerprint")
        contract["fingerprint"] = canonical_json_sha256(contract, ensure_ascii=False)
        result = {key: value for key, value in meta.items() if key not in {
            CHECKPOINT_SHA256_KEY, CHECKPOINT_ARTIFACTS_KEY, "optimizer_shards", "resolved_checkpoint",
        }}
        result.update(training_contract=contract, adamw_parameter_names=converted_names,
                      user_config={**meta["user_config"], "qkv_fusion": fused})
    else:
        converted_optimizer = None
        result = {key: meta[key] for key in ("tokenizer_fingerprint",) if key in meta}
    result.update(
        step=step, model_config=new_config, parent_checkpoint=source_identity, qkv_layout_transition=layout,
        conversion_method="qkv_adamw_layout_transition" if with_adamw_state else "qkv_weights_only",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qkv-layout-", dir=output.parent) as directory:
        staged = Path(directory) / "checkpoint"
        save_checkpoint(staged, step, converted, converted_optimizer, result)
        publish_new_directory(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--layout", choices=("split", "fused"), required=True)
    parser.add_argument("--with-adamw-state", action="store_true")
    args = parser.parse_args()
    migrate(args.source, args.output, args.step, fused=args.layout == "fused",
            with_adamw_state=args.with_adamw_state)


if __name__ == "__main__":
    main()
