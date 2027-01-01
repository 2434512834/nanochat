"""Separate serialization drift from same-seed replay drift in bench_dense_zh."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.bench_dense_zh import (
    BACKENDS, build, corpus, difference, digest, flat, snapshot, tree_equal, update, write_json,
)


def compare(a, b):
    def moments(state):
        return flat(value for item in state["optimizer"]["state"].values()
                    for value in item.values() if torch.is_tensor(value))

    return dict(exact={k: tree_equal(a[k], b[k]) for k in a},
                model=difference(flat(a["model"].values()), flat(b["model"].values())),
                moments=difference(moments(a), moments(b)))


def replay(args, train):
    model, opt = build(args, "cuda")
    original = [update(args, model, opt, train, i)[0].item() for i in range(2)]
    state = snapshot(args, model, opt, 2)
    with tempfile.TemporaryFile() as f:
        torch.save(state, f)
        f.seek(0)
        checkpoint = torch.load(f, weights_only=True)
    restored, other = build(args, "cuda")
    restored.load_state_dict(checkpoint["model"])
    other.load_state_dict(checkpoint["optimizer"], require_initialized=True)
    torch.set_rng_state(checkpoint["rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])
    boundary = snapshot(args, restored, other, checkpoint["cursor"])
    if not tree_equal(state, boundary):
        raise RuntimeError("Stored tensors, RNG or scheduler differ at the restore boundary")
    for i in (2, 3):
        original.append(update(args, model, opt, train, i)[0].item())
    final = snapshot(args, model, opt, 4)
    torch.set_rng_state(checkpoint["rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])
    tail = [update(args, restored, other, train, i)[0].item() for i in (2, 3)]
    fresh, repeat = build(args, "cuda")
    control = [update(args, fresh, repeat, train, i)[0].item() for i in range(4)]
    return dict(boundary_exact=True, losses=original, resumed_tail=tail, repeated_losses=control,
                resumed=compare(final, snapshot(args, restored, other, 4)),
                repeated=compare(final, snapshot(args, fresh, repeat, 4)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--deterministic", action="store_true")
    cli = p.parse_args()
    if cli.out.exists():
        p.error("Refusing to overwrite an earlier replay")
    manifest = json.loads((cli.run / "manifest.json").read_text())
    for path, expected in manifest["sources"].items():
        if digest(Path(path).read_bytes()) != expected:
            p.error(f"Source changed: {path}")
    args = argparse.Namespace(**manifest["args"], dataset=cli.dataset)
    inputs, _, _, identity = corpus(args)
    if identity != manifest["data"]:
        p.error("Tokenizer, split or data order changed")
    torch.use_deterministic_algorithms(cli.deterministic)
    train = tuple(t.cuda() for t in inputs)
    results = {}
    unsupported = {}
    audits = sorted(cli.run.glob("audit-*-muon.json"))
    if not audits:
        p.error("No Muon audit files in the benchmark run")
    for path in audits:
        case = path.stem.removeprefix("audit-")
        backend = case.removesuffix("-muon")
        try:
            with sdpa_kernel(getattr(SDPBackend, BACKENDS[backend])):
                results[case] = [replay(args, train) for _ in range(3)]
        except RuntimeError as exc:
            if not cli.deterministic or "No available kernel" not in str(exc):
                raise
            unsupported[case] = str(exc)
            print("unsupported deterministic backend", case, exc, flush=True)
            continue
        print(case, [item["resumed"]["model"]["max_abs"] for item in results[case]], flush=True)
    write_json(cli.out, dict(manifest_sha256=digest((cli.run / "manifest.json").read_bytes()),
                             deterministic=torch.are_deterministic_algorithms_enabled(),
                             workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                             results=results, unsupported=unsupported))


if __name__ == "__main__":
    main()
