"""Publish data, then freeze one deterministic native local-sft-v1 epoch."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from data.zh_skills.publish import SPLITS, encode, manifest_kind, publish, source, training_rows
from nanochat.training_routes.admission import parse_training_row, SplitGuard


def freeze(config, root, tokenizer, *, tokenizer_dir=None):
    from nanochat.local_recipe import build

    src = source(root)
    if tokenizer_dir is not None:
        src["tokenizer_dir"] = str(Path(tokenizer_dir).resolve())
    data = parse_training_row((Path(root) / "manifest.json").read_bytes())
    if data["config"] != config["data"]:
        raise ValueError("Data options differ from the published manifest")
    guard = SplitGuard("distill", reward=True)
    for split in ("dev", "train"):
        for row in training_rows(src, split):
            guard.check(row, split == "dev")
    spec = config["mixture"]
    if "sources" in spec or "seed" in spec or "field" in spec:
        raise ValueError("Source, field and seed are derived from the dataset")
    length = config["context"]
    if type(length) is not int or length < 1:
        raise ValueError("Invalid SFT context")
    options = dict(spec, sources=[src], field="task", seed=config["data"]["seed"])
    recipe, _, _ = build(options, tokenizer, length + 1)
    return recipe


def publish_file(output, value):
    """Publish a complete file without replacing another writer's version."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "ready"
        path.write_bytes(encode(value))
        os.link(path, output)


def near_overlap(root, paths=()):
    """Separate offline audit. Training and freezing never read sealed tasks."""
    from eval.near_overlap import scan_near_overlap
    from eval.zh_scoring import load_rows

    raw = (root / "manifest.json").read_bytes()
    manifest = parse_training_row(raw)
    kind = manifest_kind(manifest)
    splits = SPLITS[1:]
    if kind == "tracks":
        from data.zh_skills.tracks import MODULES
        if set(manifest["config"]["tracks"]) <= set(MODULES):
            splits = ("dev", "test")
    reports = {}
    earlier = [root / "train.jsonl"]
    for split in splits:
        path = root / f"{split}.jsonl"
        cases = load_rows(path, manifest["files"][path.name])
        report = scan_near_overlap(cases, [*earlier, *paths], min_contained_chars=32)
        for item, file in zip(report["sources"], earlier):
            if item["sha256"] != manifest["files"][file.name]:
                raise ValueError(f"Changed audit source {file}")
        reports[split] = report
        earlier.append(path)
    if (root / "manifest.json").read_bytes() != raw:
        raise ValueError("Manifest changed during near-duplicate audit")
    return dict(manifest_sha256=sha256(raw).hexdigest(), reports=reports,
                review_required=any(x["matches"] for x in reports.values()))


def select_tracks(config, selection):
    """Select complete tracks and an explicit one-phase quota of groups per track."""
    from data.zh_skills.tracks import plan
    available = plan(config["data"])
    weights = {}
    for token in selection:
        task, _, count = token.partition("=")
        if (task not in available or task in weights or not count.isascii()
                or not count.isdecimal() or int(count) < 1):
            raise ValueError(f"Expected unique track=positive_group_count, got {token!r}")
        weights[task] = int(count)
    if not weights:
        raise ValueError("No tracks selected")
    data = dict(config["data"], tracks={k: available[k] for k in weights})
    phase = dict(levels=[1, 2, 3, 4, 5], groups=sum(weights.values()))
    return dict(config, data=data, mixture=dict(weights=weights, phases=[phase]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("data", "freeze", "near"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--select", nargs="+", metavar="TRACK=GROUPS",
                        help="Replace a tracks schedule with one explicit phase for data and freeze")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--other-train", type=Path, action="append", default=[])
    a = parser.parse_args(argv)
    if a.action == "near":
        if not a.report or a.recipe or a.config or a.tokenizer_dir or a.select:
            parser.error("near requires --data and --report, with optional --other-train JSONL")
        audit = near_overlap(a.data, a.other_train)
        publish_file(a.report, audit)
        if audit["review_required"]:
            raise SystemExit("Review candidate near-duplicates before use: " + str(a.report))
        return
    if not a.config or a.report or a.other_train:
        parser.error("data and freeze require --config and do not accept audit flags")
    cfg = parse_training_row(a.config.read_bytes())
    if a.select:
        cfg = select_tracks(cfg, a.select)
    if a.action == "data":
        if a.recipe or a.tokenizer_dir:
            parser.error("Only freeze accepts --recipe or --tokenizer-dir")
        report = publish(cfg["data"], a.data)
    else:
        if not a.recipe:
            parser.error("freeze requires --recipe")
        from nanochat.common import get_base_dir
        from nanochat.tokenizer import RustBPETokenizer
        directory = a.tokenizer_dir or Path(get_base_dir()) / "tokenizer"
        tok = RustBPETokenizer.from_directory(directory, expected_sha256=os.getenv("NANOCHAT_TOKENIZER_SHA256"))
        plan = freeze(cfg, a.data, tok, tokenizer_dir=directory)
        publish_file(a.recipe, plan)
        report = {k: v for k, v in plan.items() if k not in ("indices", "spec")}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
