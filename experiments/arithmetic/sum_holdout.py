"""Free generation on the selection set and fresh, non-overlapping chains."""

import random
import argparse
from pathlib import Path

from filelock import FileLock
from data.parquet.quality import sha256_file
from nanochat.run_identity import _write_json_atomic
from nanochat.tokenizer import tokenizer_sha256
from experiments.arithmetic.common.dataset import new_run, read_json, write_json, write_jsonl
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.pairs import expression_key, history_pairs, pair
from experiments.arithmetic.common.provenance import artifact, load_experiment
from experiments.arithmetic.common.tokenizer import load_tokenizer
from experiments.arithmetic.check_window_sum import audit, read
from experiments.arithmetic.sum_sweep import ROOT, expand
from experiments.arithmetic.window_sum import predict


def _fresh_rows(lengths, seed, held):
    """Reserve every accepted step in held, including holdout steps before the final split."""
    rng = random.Random(seed)
    rows = []
    expressions = set()
    for n in lengths:
        for _ in range(10000):
            terms = [str(rng.randrange(100, 10**10))] + [
                str(rng.randrange(10 ** rng.randint(1, 10))) for _ in range(n - 1)
            ]
            row = {"terms": terms, "answer": str(sum(map(int, terms)))}
            keys = {pair(a, b) for a, b in expand([row])}
            key = expression_key(terms)
            if key not in expressions and keys.isdisjoint(held):
                held.update(keys)
                rows.append(row)
                expressions.add(key)
                break
        else:
            raise ValueError("Could not draw a non-overlapping addition expression")
    return rows


def frozen_final(directory, lengths, count, held, checkpoint_id, run_id):
    """Freeze the public seeded benchmark independently of the model and log each request."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "final.jsonl"
    identity = directory / "final-manifest.json"
    usage_path = directory / "final-usage.json"
    plan = {"schema_version": 1, "seed": 839921, "lengths": list(lengths), "per_length": count,
            "visibility": "public_fixed_seed"}
    with FileLock(str(directory / ".final.lock")):
        if identity.exists():
            recorded = read_json(identity)
            if any(recorded.get(k) != v for k, v in plan.items()) or sha256_file(path) != recorded["sha256"]:
                raise ValueError("The frozen final data or its generation plan differs")
            rows = read(path)
            if not held.isdisjoint(pair(a, b) for a, b in expand(rows)):
                raise ValueError("Current training, development or holdout overlaps the frozen final benchmark")
        else:
            if path.exists():
                raise ValueError("Final data exists without its frozen manifest")
            rows = _fresh_rows(lengths * count, plan["seed"], held)
            write_jsonl(path, rows)
            recorded = {**plan, "sha256": sha256_file(path)}
            _write_json_atomic(identity, recorded)
        ledger = read_json(usage_path) if usage_path.is_file() else {"uses": []}
        prior = len(ledger["uses"])
        ledger["uses"].append({"checkpoint_id": checkpoint_id, "run_id": run_id, "sha256": recorded["sha256"]})
        _write_json_atomic(usage_path, ledger)
    return rows, {**recorded, "previous_uses": prior, "manifest": str(identity.resolve())}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", default=str(ROOT / "regular/tokenizer"))
    parser.add_argument("--previous-train", action="append", type=Path, default=[])
    parser.add_argument("--previous-eval", action="append", type=Path, default=[])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--final-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--holdout-per-count", type=int, default=64)
    parser.add_argument("--final-per-count", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if min(args.holdout_per_count, args.final_per_count) < 1:
        parser.error("Holdout budgets must be positive")
    state = load_state(args.path)
    tok = load_tokenizer(args.tokenizer, state.get("sha256"))
    fingerprint = tokenizer_sha256(tok)
    lineage = load_experiment(args.path, state, fingerprint, require=args.final)
    val = read(args.data_dir / "val.jsonl")
    training_paths = list(lineage["train"])
    if not training_paths and args.path.with_suffix(".jsonl").is_file():
        # An unbound legacy file is an exclusion hint only.
        training_paths.append(args.path.with_suffix(".jsonl"))
    other_training = [*training_paths[1:], *args.previous_train]
    training = history_pairs([*training_paths, *args.previous_train])[0]
    current = history_pairs(training_paths[:1])[0]
    historical = history_pairs(other_training)[0]
    dev = {pair(a, b) for a, b in expand(val)}
    if not dev.isdisjoint(training):
        raise ValueError("Current or historical training overlaps development operands")
    candidate = args.data_dir / "train.jsonl"
    pool = history_pairs([candidate])[0] if candidate.is_file() else set()
    prior = history_pairs([*lineage["validation"], *lineage["test"], *args.previous_eval])[0]
    held = training | dev | pool | prior
    require_device(args.device)
    run = new_run(args.output_root, "sum-eval")
    lengths = (2, 4, 8, 16)
    holdout = _fresh_rows((n for n in lengths for _ in range(args.holdout_per_count)), 20261216, held)
    final_plan = None
    if args.final:
        final, final_plan = frozen_final(args.final_dir or args.output_root / "sum-final-v1", lengths,
                                       args.final_per_count, held, lineage["checkpoint_id"], run.name)
        sets = [("final", final)]
    else:
        sets = [("validation", val), ("holdout", holdout)]
    model = build_model(state["config"], device=args.device, weights=state["model"])
    for name, rows in sets:
        out = run / name
        out.mkdir()
        if training_paths and lineage["manifest"] is not None:
            (out / "train.jsonl").write_bytes(training_paths[0].read_bytes())
        elif training_paths:
            other_training = training_paths + args.previous_train
        write_jsonl(out / "val.jsonl", rows)
        keys = {pair(a, b) for a, b in expand(rows)}
        holdout_keys = {pair(a, b) for a, b in expand(holdout)}
        write_json(out / "evaluation.json", {"schema_version": 2, "split": name, "run_id": run.name,
                   "data_provenance": lineage["status"], "checkpoint": str(args.path.resolve()),
                   "checkpoint_sha256": lineage["sha256"], "tokenizer": str(Path(args.tokenizer).resolve()),
                   "tokenizer_sha256": fingerprint, "reference_sha256": sha256_file(out / "val.jsonl"),
                   "previous_train": [artifact(path, out.resolve()) for path in args.previous_train],
                   "previous_eval": [artifact(path, out.resolve()) for path in args.previous_eval],
                   "final": final_plan, "isolation": {"train_intermediate_overlap": len(keys & current),
                   "historical_overlap": len(keys & historical),
                   "validation_overlap": len(keys & dev) if name != "validation" else 0,
                   "holdout_overlap": len(keys & holdout_keys) if name == "final" else 0,
                   "final_overlap": 0 if name == "final" else None, "unique_pairs": len(keys),
                   "duplicate_pairs": sum(1 for _ in expand(rows)) - len(keys)}}, indent=2)
        pred = predict(model, tok, [r["terms"] for r in rows])
        write_json(out / "results.json", [r | y for r, y in zip(rows, pred, strict=True)], indent=2)
        print(name, flush=True)
        audit(out, other_training)


if __name__ == "__main__":
    main()
