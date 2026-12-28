"""Train or query a native GPT with one or more aligned modalities per example."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import build_model
from nanochat.corpus.release import new_directory
from nanochat.multimodal.fusion import Fusion, modality
from nanochat.multimodal.objectives import build_encoder
from nanochat.multimodal.records import Record
from nanochat.multimodal.runner import restore
from nanochat.training_routes.admission import (
    parse_training_row,
    read_jsonl_snapshot,
    required_text,
)


def read_rows(path, configs):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw)
    samples = []
    for row in read_jsonl_snapshot(raw, path):
        media = row.pop("media")
        if not isinstance(media, dict) or not media or media.keys() - configs.keys():
            raise ValueError("Expected configured modalities")
        inputs = {}
        for name, fields in media.items():
            if not isinstance(fields, dict):
                raise TypeError("Expected a media record")
            record = Record(path.resolve().parent, fields)
            inputs[name] = modality(name).reader(record, **configs[name])
            if fields:
                raise ValueError(f"Unexpected {name} fields: {sorted(fields)}")
            for value in record.digests:
                digest.update(bytes.fromhex(value))
        if row.keys() - {"prompt", "response"}:
            raise ValueError("Unexpected supervision fields")
        samples.append(
            (required_text(row["prompt"], "prompt"), row.get("response"), inputs)
        )
    if not samples:
        raise ValueError("Empty fusion data")
    return samples, digest.hexdigest()


def run(args):
    device = torch.device(args.device)
    torch.manual_seed(42)
    training = args.out is not None
    saved = args.load or args.resume
    if training and args.out.exists():
        raise FileExistsError(args.out)
    decoder, tok, meta = build_model(
        args.source,
        args.step,
        device,
        "train" if training else "eval",
        attention_backend="sdpa",
    )
    if saved is None:
        configs = parse_training_row(args.config.read_bytes())
        encoders = {}
        for name, config in configs.items():
            spec = modality(name)
            checkpoint = config.pop("checkpoint", None)
            if checkpoint is None:
                encoders[name] = build_encoder(spec, config)
            else:
                model, state = restore(spec, args.config.parent / checkpoint)
                if state["config"] != config:
                    raise ValueError("Encoder configuration mismatch")
                encoders[name] = model.encoder
    else:
        manifest = parse_training_row((saved / "manifest.json").read_bytes())
        path = saved / "joint.pt"
        if (
            manifest["source"] != meta["checkpoint_id"]
            or manifest["sha256"] != sha256_file(path)
            or manifest["version"] != 1
        ):
            raise ValueError("Source or joint checkpoint changed")
        configs = manifest["configs"]
        encoders = {
            name: build_encoder(modality(name), config)
            for name, config in configs.items()
        }
    net = Fusion(decoder, encoders).to(device)
    samples, digest = read_rows(args.data, configs)
    completed = 0
    if saved is not None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if manifest["sha256"] != sha256_file(path):
            raise ValueError("Checkpoint changed during load")
        net.load_state_dict(state["model"])
        if not all(p.isfinite().all() for p in net.parameters()):
            raise ValueError("Nonfinite saved model")
    if training:
        if args.epochs < 1:
            raise ValueError("Positive epochs required")
        net.train()
        opt = mixed_optimizer(net, lr=1e-4, weight_decay=0.0)
        if saved is not None:
            completed = manifest["updates"]
            if (
                manifest["data_sha256"] != digest
                or type(completed) is not int
                or completed <= 0
                or completed % len(samples)
                or manifest.get("device") != args.device
                or any(state.get(k) != v for k, v in manifest.items() if k != "sha256")
            ):
                raise ValueError("Incompatible fusion resume")
            opt.load_state_dict(state["optimizer"])
            if (
                not opt.state
                or any(g["lr"] != 1e-4 for g in opt.param_groups)
                or any(
                    not 0 < item["step"].item() <= completed
                    or not all(t.isfinite().all() for t in item.values())
                    for item in opt.state.values()
                )
            ):
                raise ValueError("Invalid optimizer state")
            torch.set_rng_state(state["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
    else:
        net.eval()
    results = []
    for _ in range(args.epochs if training else 1):
        for question, answer, inputs in samples:
            media = {
                k: tuple(t.unsqueeze(0).to(device) for t in v)
                for k, v in inputs.items()
            }
            if not training:
                tokens = torch.tensor([tok.render_next_turn(question)], device=device)
                ids = net.generate(
                    tokens,
                    media,
                    args.max_tokens,
                    eos=tok.encode_special("<|assistant_end|>"),
                )
                results.append(tok.decode(ids))
                continue
            messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": required_text(answer, "response")},
            ]
            ids, mask = tok.render_conversation({"messages": messages})
            x = torch.tensor([ids[:-1]], device=device)
            y = torch.tensor(
                [
                    [
                        v if keep else -1
                        for v, keep in zip(ids[1:], mask[1:], strict=True)
                    ]
                ],
                device=device,
            )
            opt.zero_grad(set_to_none=True)
            loss = net(x, media, y)
            if not loss.isfinite():
                raise ValueError("Non-finite fusion loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            before = decoder.lm_head.weight.detach().clone()
            opt.step()
            delta = (decoder.lm_head.weight.detach() - before).float().norm()
            if not (grad > 0 and delta > 0 and delta.isfinite()):
                raise ValueError("Ineffective joint update")
            results.append(
                {"loss": loss.item(), "grad": grad.item(), "head_delta": delta.item()}
            )
    if training:
        if not all(
            v.isfinite().all()
            for v in (
                *net.parameters(),
                *(t for s in opt.state.values() for t in s.values()),
            )
        ):
            raise ValueError("Non-finite joint state")
        with new_directory(args.out) as tmp:
            record = {
                "version": 1,
                "source": meta["checkpoint_id"],
                "configs": configs,
                "data_sha256": digest,
                "device": args.device,
                "updates": completed + len(results),
            }
            torch.save(
                dict(
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    **record,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                ),
                tmp / "joint.pt",
            )
            record["sha256"] = sha256_file(tmp / "joint.pt")
            (tmp / "manifest.json").write_text(json.dumps(record), encoding="utf8")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    init = p.add_mutually_exclusive_group()
    init.add_argument("--config", type=Path)
    init.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--load", type=Path)
    args = p.parse_args()
    if bool(args.out) != bool(args.config or args.resume):
        p.error(
            "Training needs --config or --resume. Inference uses the saved configuration."
        )
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
