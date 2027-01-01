"""Single-rank research saves. Publish immutable payloads before the completion record."""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import torch

from .config import unique
from nanochat.corpus.fixed_batches import digest


def publish(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def record(path, data):
    publish(
        path,
        (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n").encode(),
    )


def source_id(recipe):
    here = Path(__file__).resolve().parent
    sources = [
        here / (name + ".py")
        for name in ("config", "model", "position", "data", "checkpoint", "experiment", "evaluation")
    ]
    if recipe.evaluation.web:
        sources.extend(
            [here / "web.py", here / "web_eval.py", here.parent / "research/advanced_llm/web/suite.json"]
        )
    if recipe.evaluation.reasoning:
        sources.extend([here / "reasoning.py", here.parent / "data/reasoning_corpus.py"])
    sources.extend((here.parent / "nanochat").rglob("*.py"))
    sources.extend(here.parent / x for x in ("scripts/bench_dense_zh.py", "eval/fixed_scoring.py"))
    identity = hashlib.sha256()
    for path in sorted(sources):
        identity.update(str(path.relative_to(here.parent)).encode())
        identity.update(hashlib.sha256(path.read_bytes()).digest())
    return identity.hexdigest()


def save(folder, net, opt, identity, steps):
    payload = dict(
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        identity=identity,
        cursor=len(steps),
        steps=steps,
        cpu_rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state() if net.get_device().type == "cuda" else None,
    )
    stream = BytesIO()
    torch.save(payload, stream)
    raw = stream.getvalue()
    path = folder / f"step-{len(steps):06}.json"
    publish(path.with_suffix(".pt"), raw)
    stamp = digest(raw)
    record(path, {"sha256": stamp, "cursor": len(steps), "format": "advanced-v1"})
    return path, stamp


def read(path):
    path = Path(path)
    stamp = json.loads(path.read_bytes(), object_pairs_hook=unique)
    raw = path.with_suffix(".pt").read_bytes()
    if stamp["format"] != "advanced-v1" or digest(raw) != stamp["sha256"]:
        raise ValueError("Checkpoint integrity mismatch")
    state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if (
        type(stamp["cursor"]) is not int
        or stamp["cursor"] != len(state["steps"])
        or (state["cursor"] != stamp["cursor"] or state["cursor"] < 1)
    ):
        raise ValueError("Checkpoint cursor mismatch")
    return state, stamp["sha256"]


def restore(path, net, opt, identity):
    state, _ = read(path)
    if identity != state["identity"]:
        raise ValueError("Resume configuration, source, runtime or input mismatch")
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["gpu_rng"] is not None:
        torch.cuda.set_rng_state(state["gpu_rng"])
    return state["steps"]
