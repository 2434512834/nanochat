"""Small single-device training and evaluation shared by the four media CLIs."""

import argparse
import io
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.training_routes.admission import parse_training_row

from .objectives import Recognizer, build_encoder, edit_distance, vocabulary
from .records import load_dataset


def _publish(state, destination):
    """One complete torch archive per checkpoint. Never replace an existing run."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def _read(spec, path):
    snapshot = io.BytesIO(Path(path).read_bytes())
    with zipfile.ZipFile(snapshot) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt tensor archive")
    snapshot.seek(0)
    state = torch.load(snapshot, weights_only=True, map_location="cpu")
    if state.get("schema") != 1 or state.get("modality") != spec.name:
        raise ValueError("Wrong modality or unsupported checkpoint version")
    return state


def _encoder(spec, config):
    # Model initialization is the only stochastic operation. Preserve caller RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        return build_encoder(spec, config)


def _create(encoder, config, labels, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        return Recognizer(encoder, config["task"], labels).to(device)


def _load_weights(model, state):
    model.load_state_dict(state["model"], strict=True)
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("Nonfinite checkpoint weights")


def restore(spec, checkpoint, device="cpu"):
    state = _read(spec, checkpoint)
    encoder = _encoder(spec, state["config"])
    model = _create(encoder, state["config"], state["labels"], device)
    _load_weights(model, state)
    return model.eval(), state


def _step(model, optimizer, sample, device):
    optimizer.zero_grad(set_to_none=True)
    logits = model(*sample.batch(device))
    loss = model.loss(logits, sample.label)
    if not loss.isfinite():
        raise ValueError("Nonfinite supervised loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if norm == 0:
        raise ValueError("Zero supervised gradient")
    params = [p for p in model.parameters() if p.grad is not None]
    before = [p.detach().clone() for p in params]
    optimizer.step()
    with torch.no_grad():
        delta = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(p - q) for p, q in zip(params, before, strict=True)])
        )
        moments = [v for p in params for key, v in optimizer.state[p].items() if key != "step"]
        if not delta.isfinite() or delta == 0 or not torch.stack([t.isfinite().all() for t in moments]).all():
            raise ValueError("Invalid parameter update or optimizer state")
    return {"loss": loss.item(), "grad_norm": norm.item(), "update_norm": delta.item()}


def _resume_optimizer(model, optimizer, previous):
    optimizer.load_state_dict(previous["optimizer"])
    group = optimizer.param_groups[0]
    if any(group[k] != v for k, v in optimizer.defaults.items()):
        raise ValueError("Optimizer configuration mismatch")
    active = [name for name, p in model.named_parameters() if p in optimizer.state]
    if not active or active != previous["updated_parameters"]:
        raise ValueError("Missing or mismatched optimizer state")
    for p, state in optimizer.state.items():
        if (
            state.get("step") is None
            or state["step"].item() != previous["step"]
            or any(
                k not in state or state[k].shape != p.shape or not state[k].isfinite().all()
                for k in ("exp_avg", "exp_avg_sq")
            )
            or (state["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("Corrupt optimizer state")


def train(spec, *, config, data, out, device="cpu", epochs=1, lr=0.001, resume=None):
    """Train for additional complete epochs in manifest order."""
    if type(epochs) is not int or epochs <= 0 or type(lr) not in (float, int) or not 0 < lr < math.inf:
        raise ValueError("Expected positive epochs and finite positive learning rate")
    if Path(out).exists():
        raise FileExistsError(out)
    config = parse_training_row(Path(config).read_bytes())
    encoder = _encoder(spec, config)
    samples, digest = load_dataset(spec, data, config)
    labels = vocabulary(config["task"], samples)
    model = _create(encoder, config, labels, device)
    completed = 0
    if resume is not None:
        previous = _read(spec, resume)
        completed = previous["epochs"]
        if (
            previous["config"] != config
            or previous["data_sha256"] != digest
            or previous["labels"] != labels
            or previous["lr"] != lr
            or previous["step"] != completed * len(samples)
        ):
            raise ValueError("Resume data, configuration or training state mismatch")
        _load_weights(model, previous)
    optimizer = mixed_optimizer(model, lr=lr, weight_decay=0.0)
    if resume is not None:
        _resume_optimizer(model, optimizer, previous)
    model.train()
    for _ in range(epochs):
        for sample in samples:
            metrics = _step(model, optimizer, sample, device)
    summary = dict(
        modality=spec.name,
        epochs=completed + epochs,
        step=(completed + epochs) * len(samples),
        data_sha256=digest,
        **metrics,
    )
    _publish(
        dict(
            schema=1,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            updated_parameters=[name for name, p in model.named_parameters() if p in optimizer.state],
            config=config,
            lr=lr,
            labels=labels,
            media=sorted({d for s in samples for d in s.media}),
            **summary,
        ),
        out,
    )
    return summary


@torch.inference_mode()
def predict(spec, *, data, checkpoint, device="cpu", evaluate=False):
    model, state = restore(spec, checkpoint, device)
    samples, digest = load_dataset(spec, data, state["config"], supervised=evaluate)
    predictions = [model.decode(model(*s.batch(device))) for s in samples]
    report = {
        "modality": spec.name,
        "task": state["config"]["task"],
        "count": len(samples),
        "data_sha256": digest,
        "predictions": predictions,
    }
    if evaluate:
        seen = set(state["media"])
        report["train_media_overlap"] = sum(bool(seen.intersection(s.media)) for s in samples)
        pairs = list(zip(predictions, (s.label for s in samples), strict=True))
        report["accuracy"] = sum(p == t for p, t in pairs) / len(pairs)
        if model.transcribe:
            report["cer"] = sum(edit_distance(p, t) for p, t in pairs) / sum(len(t) for _, t in pairs)
    return report


def cli(spec, command=None):
    parser = argparse.ArgumentParser(description=f"Local supervised {spec.name} models")
    sub = parser.add_subparsers(dest="command", required=True) if command is None else None
    for name in ("train", "infer", "evaluate") if command is None else (command,):
        p = sub.add_parser(name) if sub else parser
        p.add_argument("--data", required=True, type=Path)
        p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        if name == "train":
            p.add_argument("--config", required=True, type=Path)
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--epochs", default=1, type=int)
            p.add_argument("--lr", default=0.001, type=float)
            p.add_argument("--resume", type=Path)
        else:
            p.add_argument("--checkpoint", required=True, type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("command", command)
    if mode == "train":
        result = train(spec, **args)
    else:
        result = predict(spec, evaluate=mode == "evaluate", **args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
