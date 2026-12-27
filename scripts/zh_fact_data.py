"""Publish paired single-hop cases or freeze two finite native SFT recipes offline."""

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.zh_skills.fact_binding import REVISION, TASK, group
from data.zh_skills.publish import FORMAT, SPLITS, VERSION, encode
from nanochat.training_routes.admission import (
    SplitGuard,
    parse_training_row,
    prompt_key,
)
from scripts.zh_curriculum import near_overlap


@contextmanager
def _new_directory(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(temp) / "ready"
        stage.mkdir()
        yield stage
        stage.rename(output)


def _project(row):
    return {
        "messages": row["messages"],
        "task": TASK,
        "group_id": row["group_id"],
        "sample_id": row["id"],
        "document_id": row["document_id"],
        "split": row["split"],
    }


def publish(output, groups, *, seed=42, evidence=False, controls=False):
    if set(groups) != set(SPLITS) or any(type(n) is not int or n <= 0 for n in groups.values()):
        raise ValueError("Use positive group counts in all four partitions")
    config = {"seed": seed, "groups": groups, "evidence": evidence, "tasks": [TASK]}
    if controls:
        config["controls"] = True
    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "generator_revisions": {TASK: REVISION},
        "config": config,
        "counts": {},
        "files": {},
    }
    with _new_directory(output) as stage:

        def write(name, rows):
            raw = b"".join(encode(row) for row in rows)
            path = stage / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
            manifest["files"][name] = sha256(raw).hexdigest()
            manifest["counts"][name] = len(rows)

        guard = SplitGuard("distill", reward=True)
        for split in ("dev", "test", "ood", "train"):
            rows, branches, seen = [], {"A": [], "B": []}, set()
            for i in range(groups[split]):
                cases = group(split, i, seed=seed, evidence=evidence, controls=controls)
                for case in cases:
                    if case["split"] != split:
                        raise ValueError("Fact-binding split does not match its scheduled partition")
                    # Register sealed identities for overlap checking without
                    # submitting those records to the trainer as validation.
                    audit_case = ({key: value for key, value in case.items() if key != "split"}
                                  if split in ("test", "ood") else case)
                    guard.check(audit_case, split != "train")
                    key = prompt_key(case["messages"][0]["content"])
                    if key in seen:
                        raise ValueError(f"Duplicate fact-binding prompt in {split}")
                    seen.add(key)
                rows.extend(cases)
                # Only original and exchanged, fully supported answers enter this
                # stage. The validation loss uses the same two cases for both arms.
                if split in ("train", "dev"):
                    for arm, records in branches.items():
                        second = 2 if split == "train" and arm == "A" else 1
                        records.extend((_project(cases[0]), _project(cases[second])))
            write(f"{split}.jsonl", rows)
            for arm, records in branches.items():
                if records:
                    write(f"{arm}/{split}.jsonl", records)
        (stage / "manifest.json").write_bytes(encode(manifest))
        # The train pool contains the union of both branches. Run the existing
        # shingle audit against all earlier splits, outside the trainer.
        audit = near_overlap(stage)
        if audit["review_required"]:
            raise ValueError("Near-duplicate fact-binding prompts require review")
        for report in audit["reports"].values():
            for source in report["sources"]:
                source["path"] = Path(source["path"]).name
        (stage / "near.json").write_bytes(encode(audit))
    return manifest


def _check_tokens(tokenizer, rows):
    from nanochat.chat_protocol import render_supervised_conversation

    eos = tokenizer.encode_special("<|assistant_end|>")
    for row in rows:
        ids, mask, _ = render_supervised_conversation(tokenizer, row)
        target = [*tokenizer.encode(row["messages"][-1]["content"]), eos]
        if (
            ids[-len(target) :] != target
            or mask != [0] * (len(ids) - len(target)) + [1] * len(target)
            or row["supervised"] != len(target)
        ):
            raise ValueError("Incomplete supervision, missing EOS or prompt tokens in loss")


def freeze(root, tokenizer, *, context, repeats=1):
    """Only read the training views and dev. Never tokenize or select on test/ood."""
    from nanochat.local_recipe import build

    if any(type(n) is not int or n < 1 for n in (context, repeats)):
        raise ValueError("Positive SFT context and exposure count required")
    root = Path(root).resolve()
    raw = (root / "manifest.json").read_bytes()
    manifest = parse_training_row(raw)
    audit = parse_training_row((root / "near.json").read_bytes())
    if (
        manifest.get("generator_revisions") != {TASK: REVISION}
        or audit["manifest_sha256"] != sha256(raw).hexdigest()
        or audit["review_required"] is not False
    ):
        raise ValueError("Missing or stale fact-binding audit")
    plans = {}
    n = 2 * manifest["config"]["groups"]["train"]
    for arm in ("A", "B"):
        files = {name: manifest["files"][f"{arm}/{name}"] for name in ("train.jsonl", "dev.jsonl")}
        src = {
            "id": TASK,
            "kind": "jsonl",
            "path": str(root / arm),
            "files": files,
            "dataset_version": REVISION,
            "origin": "synthetic",
            "publication_sha256": audit["manifest_sha256"],
        }
        spec = {
            "sources": [src],
            "field": "task",
            "weights": {TASK: 1},
            "seed": manifest["config"]["seed"],
            "samples": n * repeats,
            "caps": dict.fromkeys(("sample_id", "content", "cluster"), repeats),
            "freeze_sources": True,
            "source_limits": {TASK: {"min_coverage": 1, "max_exposures": repeats}},
        }
        plan, train, dev = build(spec, tokenizer, context + 1)
        _check_tokens(tokenizer, dev)
        _check_tokens(tokenizer, train[:n])
        if arm == "A":
            targets = [r["messages"][-1]["content"] for r in train]
            validation = dev
        elif validation != dev or targets != [r["messages"][-1]["content"] for r in train]:
            raise ValueError("Validation or per-position supervision differs between arms")
        plans[arm] = plan
    if (root / "manifest.json").read_bytes() != raw:
        raise ValueError("Publication changed during recipe construction")
    return plans


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    data = sub.add_parser("data", allow_abbrev=False)
    data.add_argument("--data", type=Path, required=True)
    data.add_argument("--seed", type=int, default=42)
    for split in SPLITS:
        data.add_argument(f"--{split}-groups", type=int, default=128 if split == "train" else 8)
    data.add_argument("--evidence", action="store_true")
    data.add_argument("--controls", action="store_true", help="Add four matched wording controls to held-out scenes")
    plan = sub.add_parser("freeze", allow_abbrev=False)
    plan.add_argument("--data", type=Path, required=True)
    plan.add_argument("--checkpoint-dir", type=Path, required=True)
    plan.add_argument("--step", type=int, required=True)
    plan.add_argument("--context", type=int, default=512)
    plan.add_argument("--repeats", type=int, default=1)
    plan.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "data":
        counts = {s: getattr(args, s + "_groups") for s in SPLITS}
        report = publish(args.data, counts, seed=args.seed, evidence=args.evidence, controls=args.controls)
    else:
        import torch

        from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer

        _, _, meta, tok = load_checkpoint_with_tokenizer(args.checkpoint_dir, args.step, torch.device("cpu"))
        report = {
            "checkpoint_id": meta["checkpoint_id"],
            "step": args.step,
            "tokenizer": meta["tokenizer"]["sha256"],
            "context": args.context,
            "repeats": args.repeats,
            "files": {},
            "exposure": {},
        }
        with _new_directory(args.output) as stage:
            for arm, recipe in freeze(args.data, tok, context=args.context, repeats=args.repeats).items():
                path = stage / (arm + ".json")
                raw = encode(recipe)
                path.write_bytes(raw)
                report["files"][path.name] = sha256(raw).hexdigest()
                report["exposure"][arm] = recipe["source_audit"]["coverage"][TASK]
            (stage / "manifest.json").write_bytes(encode(report))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
