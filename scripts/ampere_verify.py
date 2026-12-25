"""Exact continuation checks on two independent BASE trajectories."""

import hashlib
import json
import tempfile
from pathlib import Path

import torch

from nanochat.checkpoint_manager import _verify_manifest_files
from scripts.ampere_bench import digest, write


def tensor_digest(values):
    h = hashlib.sha256()
    for v in values:
        if v is None:
            raise ValueError("Missing gradient")
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def identical(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and torch.isfinite(a).all().item()
            and torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(identical, a, b))
    return a == b


def snapshot(root, n):
    root = root / "base_checkpoints/trial"
    meta = json.loads((root / f"meta_{n:06}.json").read_bytes())
    _verify_manifest_files(root, n, meta)
    result = {
        k: meta[k]
        for k in ("training_schedule", "dataloader", "val_bpb", "model_init_seed")
    }
    result["rng"] = meta["loop_state"]["torch_rng_states"]
    hashes = {}
    for filename, key in (
        (f"model_{n:06}.pt", "model_state_dict"),
        (f"optim_{n:06}_rank0.pt", "optimizer_state_dict"),
    ):
        path = root / filename
        hashes[filename] = digest(path)
        bundle = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        if bundle["checkpoint_id"] != meta["checkpoint_id"]:
            raise ValueError("Mixed checkpoint identities")
        result[key] = bundle[key]
    return result, hashes


def verify(a, out, trial):
    report = {}
    for steps in (4, 100):
        with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
            full, split = Path(tmp) / "full", Path(tmp) / "split"

            def run(name, base, steps=steps, **kw):
                directory = out / f"{steps}-{name}"
                trial(
                    a,
                    directory,
                    a.depth,
                    a.length,
                    a.batch,
                    a.case,
                    steps,
                    base=base,
                    **kw,
                )
                return json.loads((directory / "updates.json").read_bytes())

            expected = run("full", full)
            actual = run("first", split, pause=steps // 2)
            actual += run("resume", split, resume=steps // 2)
            left, sha1 = snapshot(full, steps)
            right, sha2 = snapshot(split, steps)
            checks = {k: identical(v, right[k]) for k, v in left.items()}
            for field in (
                "step",
                "loss_nats_sum",
                "valid_targets",
                "learning_rates",
                "optimizer_stats",
                "grad_sha256",
                "weights_sha256",
            ):
                checks[field] = identical(
                    [e[field] for e in expected], [e[field] for e in actual]
                )
            report[steps] = {
                "equal": checks,
                "continuous_sha256": sha1,
                "resumed_sha256": sha2,
                "replays_after_resume": actual[-1]["graph_replays"],
            }
            write(out / "resume_validation.json", report)
            del left, right
    if not all(all(row["equal"].values()) for row in report.values()):
        raise RuntimeError("Continuation differs. See resume_validation.json")
