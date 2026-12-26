"""Freeze equal-target Chinese replay arms and measure forgetting after SFT."""
import argparse
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.zh_skills.publish import encode, source
from eval.fixed_scoring import fingerprint_protocol
from eval.zh_scoring import UNVERIFIED, compare_reports
from nanochat import local_recipe
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.training_ops.mixture import source_files
from nanochat.training_ops.recipe_sources import split_guard
from nanochat.training_routes.admission import SplitGuard, parse_training_row, required_text
from scripts import sft_cycle
from scripts.zh_curriculum import publish_file


RATES = (0, 5, 10, 20)
DOMAINS = ("specialist", "general")


def _exact(groups, target):
    """Choose whole groups. Binary bundles encode bounded counts of equal costs."""
    if target == 0:
        return []
    if sum(cost for cost, _ in groups) < target:
        raise ValueError(f"Insufficient supervision for {target} targets")
    by_cost = defaultdict(list)
    for cost, rows in groups:
        by_cost[cost].append(rows)
    reachable = 1  # Bit k is set iff a subset has exactly k supervised targets.
    mask = (1 << (target + 1)) - 1
    history = []
    for cost, choices in by_cost.items():
        start, count = 0, 1
        while start < len(choices):
            bundle = choices[start:start + count]
            size = cost * len(bundle)
            if size <= target:
                previous = reachable
                reachable |= (previous << size) & mask
                if previous != reachable:
                    history.append((previous, size, bundle))
            if reachable >> target:
                selected = []
                for earlier, weight, batch in reversed(history):
                    if not (earlier >> target) & 1:
                        selected.extend(row for group in batch for row in group)
                        target -= weight
                return selected
            start += count
            count *= 2
    raise ValueError(f"No whole-group subset yields exactly {target} supervised targets")


def _select(groups, target):
    # Keep the shuffled mix in the bulk of the draw. If no suffix can close
    # the budget, reconsider all groups before declaring the budget impossible.
    remaining, prefix = target, []
    for i, (cost, rows) in enumerate(groups):
        if cost > remaining:
            try:
                return prefix + _exact(groups[i:], remaining)
            except ValueError:
                return _exact(groups, target)
        prefix.extend(rows)
        remaining -= cost
        if not remaining:
            return prefix
    raise ValueError(f"Insufficient supervision for {target} targets")


def _pools(sources, tokenizer, capacity, seed):
    guard = SplitGuard("distill", reward=True, session_isolation=True)
    pools, dev = {}, []
    originals = {"train": [], "dev": []}
    seen, rendered, owners = set(), set(), {}
    for split in ("dev", "train"):
        for src in sources:
            domain = src["id"]
            groups = defaultdict(list)
            data = local_recipe._source(src, split)
            if not data:
                raise ValueError(f"Empty {split} source: {domain}")
            for i, row in enumerate(data):
                if row.get("split", split) != split or {"agent_metadata", "agent_skip"} & row.keys():
                    raise ValueError(f"Invalid {split} SFT row {domain}:{i}")
                guard.check(row, split == "dev")
                originals[split].append(row)
                ids, mask, _ = render_supervised_conversation(tokenizer, row)
                cost = sum(mask[1:])
                if len(ids) > capacity or not cost or mask[0]:
                    raise ValueError(f"Incomplete or overlong supervision: {domain}:{i}")
                identity = f"{domain}/{split}/{row.get('sample_id', i)}"
                key = local_recipe.digest(ids)
                if identity in seen or key in rendered:
                    raise ValueError("Duplicate replay identity or rendered conversation")
                seen.add(identity)
                rendered.add(key)
                item = dict(messages=row["messages"], sample_id=identity, split=split, domain=domain,
                            task=row.get("task", "conversation"))
                if "group_id" in row:
                    item["group_id"] = row["group_id"]
                if split == "dev":
                    dev.append(item)
                    continue
                group = ("group", str(row["group_id"])) if "group_id" in row else ("row", identity)
                if owners.setdefault(group, domain) != domain:
                    raise ValueError("A training group crosses replay domains")
                groups[group].append((cost, item))
            if split == "train":
                pool = [(sum(n for n, _ in group), [r for _, r in group]) for group in groups.values()]
                random.Random(f"{seed}:{domain}").shuffle(pool)
                pools[domain] = pool
    split_guard(originals["train"], originals["dev"])
    return pools, dev


def _arm(stage, destination, pools, dev, tokenizer, capacity, seed, total, percent, version):
    stage.mkdir()
    amounts = {"specialist": total - total * percent // 100, "general": total * percent // 100}
    weights = {k: n for k, n in amounts.items() if n}
    train = [row for domain, count in weights.items() for row in _select(pools[domain], count)]
    for split, rows in (("train", train), ("dev", dev)):
        with (stage / f"{split}.jsonl").open("xb") as stream:
            for row in rows:
                stream.write(encode(row))
    src = dict(id="replay", kind="jsonl", path=str(stage), dataset_version=version)
    spec = dict(sources=[src], field="domain", weight_unit="supervised", seed=seed,
                weights=weights, samples=len(train), max_weight_error=0,
                coverage=dict(min_supervised_tokens=total,
                              supervised_shares={k: n / total for k, n in weights.items()},
                              max_share_error=0),
                allocation=dict(global_budget=dict(supervised=total), max_repeats=0))
    plan, _, _ = local_recipe.build(spec, tokenizer, capacity)
    if plan["coverage"]["supervised"] != weights or len(plan["indices"]) != len(train):
        raise ValueError("Native SFT plan changed the replay supervision budget")
    # The source audit binds relative file names and bytes. Only the directory
    # changes in the atomic rename, so bind the final path before publication.
    plan["spec"]["sources"][0]["path"] = str(destination)
    del plan["recipe_sha256"]
    plan["recipe_sha256"] = local_recipe.digest(plan)
    (stage / "recipe.json").write_bytes(encode(plan))
    return dict(recipe_sha256=plan["recipe_sha256"], supervised=amounts, samples=len(train),
                files=plan["source_audit"]["files"]["replay"])


def freeze(specialist, general, tokenizer, output, *, total, length, seed=42,
           specialist_kind="zh", general_kind="zh"):
    if (type(total) is not int or total <= 0 or total % 20 or type(length) is not int
            or length < 1 or type(seed) is not int):
        raise ValueError("Need a positive multiple of 20 targets, a positive context and integer seed")
    sources = []
    for name, root, kind in (("specialist", specialist, specialist_kind), ("general", general, general_kind)):
        if kind not in ("zh", "jsonl"):
            raise ValueError("Expected zh or jsonl data")
        src = source(root) if kind == "zh" else dict(kind=kind, path=str(Path(root).resolve()))
        sources.append(dict(src, id=name))
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.parent.resolve() / output.name
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        files = source_files(dict(sources=sources))
        pools, dev = _pools(sources, tokenizer, length + 1, seed)
        stage = Path(tmp) / "ready"
        stage.mkdir()
        version = local_recipe.digest(files)
        arms = {}
        for percent in RATES:
            name = f"replay-{percent}"
            arms[name] = _arm(stage / name, output / name, pools, dev, tokenizer, length + 1,
                              seed, total, percent, version)
        manifest = dict(format="zh-replay-v1", seed=seed, supervised_tokens=total, max_seq_len=length,
                        sources=sources, files=files, arms=arms)
        (stage / "manifest.json").write_bytes(encode(manifest))
        if source_files(dict(sources=sources)) != files:
            raise ValueError("Replay source bytes changed during freezing")
        stage.rename(output)
    return manifest


def _verified_items(report, checkpoint, tokenizer):
    items, protocol, suite = report["items"], report["protocol"], report["suite"]
    settings = protocol["settings"]
    expected = fingerprint_protocol(suite_sha256=suite["sha256"], tokenizer_sha256=tokenizer,
                                    checkpoint_id=checkpoint, settings=settings)
    if (protocol != expected or report["model"]["checkpoint_id"] != checkpoint
            or suite["split"] not in ("dev", "test", "ood") or suite["split"] != settings["split"]
            or not items or report["summary"]["turns"] != len(items)
            or sorted({r["task"] for r in items}) != settings["tasks"]):
        raise ValueError("Incomplete or mismatched evaluation protocol, tokenizer or checkpoint")
    indexed = {}
    for row in items:
        key = required_text(row["id"], "turn ID")
        if key in indexed or (row["correct"] is not None and type(row["correct"]) is not bool):
            raise ValueError("Invalid or duplicate turn decision")
        indexed[key] = row
    return indexed


def _retention(old, new, meta, tokenizer):
    before = _verified_items(old, meta["sft_parent_id"], tokenizer)
    after = _verified_items(new, meta["checkpoint_id"], tokenizer)
    change = compare_reports(old, new)
    if (new["model"]["step"] != meta["step"] or old["suite"] != new["suite"]
            or any(before[k][field] != after[k][field] for k in before
                   for field in ("task", "skill", "group_id", "scoring", "answer"))):
        raise ValueError("Different evaluation items, references or checkpoint step")
    closed = sum(r["correct"] is not None for r in before.values())
    prior, current = (sum(r["correct"] is True for r in rows.values()) for rows in (before, after))
    kept = prior - len(change["regressed_ids"])
    return dict(protocol_sha256=new["protocol"]["protocol_sha256"], closed_turns=closed,
                unscored_turns=len(before) - closed, previous_correct=prior, retained=kept,
                retention_rate=kept / prior if prior else UNVERIFIED,
                baseline_accuracy=prior / closed if closed else UNVERIFIED,
                accuracy=current / closed if closed else UNVERIFIED,
                accuracy_delta=(current - prior) / closed if closed else UNVERIFIED, **change)


def compare(recipe, meta, reports):
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, recipe, conditional_embedding=meta["model_config"].get("conditional_embedding", False))
    plan = sft_cycle.validate(stage)
    if (not sft_cycle.complete(stage, meta, meta["step"])
            or meta["sampling_state"]["recipe_sha256"] != plan["recipe_sha256"]
            or meta["sft_parent_id"] == meta["checkpoint_id"]):
        raise ValueError("Need a complete replay epoch from a distinct parent checkpoint")
    actual = meta["sft_exposures"]["local_distribution"]["domain"]
    total = meta["sft_coverage"]["effective_targets"]
    amounts = {name: actual.get(name, {}).get("supervised", 0) for name in DOMAINS}
    percent, remainder = divmod(100 * amounts["general"], total)
    if (plan["spec"]["field"] != "domain" or plan["spec"]["weight_unit"] != "supervised"
            or sum(amounts.values()) != total or remainder or percent not in RATES
            or plan["spec"]["weights"] != {k: n for k, n in amounts.items() if n}):
        raise ValueError("Unexpected committed replay mix")
    seen, metrics = set(), {}
    for domain in DOMAINS:
        old, new = reports[domain]
        metrics[domain] = _retention(old, new, meta, plan["tokenizer"])
        keys = {(old["suite"]["sha256"], row["id"]) for row in old["items"]}
        if keys & seen:
            raise ValueError("Specialist and general evaluation turns overlap")
        seen.update(keys)
    return dict(format="zh-replay-comparison-v1", recipe_sha256=plan["recipe_sha256"],
                checkpoint_id=meta["checkpoint_id"], parent_id=meta["sft_parent_id"],
                replay_percent=percent, supervised_tokens=total, supervised=amounts, metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("freeze", allow_abbrev=False)
    measure = commands.add_parser("compare", allow_abbrev=False)
    for name in DOMAINS:
        build.add_argument("--" + name, type=Path, required=True)
        build.add_argument("--" + name + "-kind", choices=("zh", "jsonl"), default="zh")
        measure.add_argument("--" + name, type=Path, nargs=2, metavar=("BEFORE", "AFTER"), required=True)
    for command in (build, measure):
        command.add_argument("--output", type=Path, required=True)
    build.add_argument("--tokenizer-dir", type=Path, required=True)
    build.add_argument("--max-seq-len", type=int, required=True)
    build.add_argument("--supervised-tokens", type=int, required=True)
    build.add_argument("--seed", type=int, default=42)
    measure.add_argument("--recipe", type=Path, required=True)
    measure.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        from nanochat.tokenizer import RustBPETokenizer
        tok = RustBPETokenizer.from_directory(args.tokenizer_dir,
                                              expected_sha256=os.getenv("NANOCHAT_TOKENIZER_SHA256"))
        freeze(args.specialist, args.general, tok, args.output, length=args.max_seq_len,
               total=args.supervised_tokens, seed=args.seed, specialist_kind=args.specialist_kind,
               general_kind=args.general_kind)
    else:
        from nanochat.checkpoint_manager import read_checkpoint_summary_data
        inputs = [args.recipe, *args.specialist, *args.general]
        hashes = {p: sha256(p.read_bytes()).hexdigest() for p in inputs}
        reports = {name: [parse_training_row(p.read_bytes()) for p in getattr(args, name)] for name in DOMAINS}
        step = reports["specialist"][1]["model"]["step"]
        if type(step) is not int or step <= 0:
            raise ValueError("Expected a positive SFT checkpoint step")
        meta, _ = read_checkpoint_summary_data(args.checkpoint_dir, step)
        result = compare(args.recipe, meta, reports)
        if any(sha256(path.read_bytes()).hexdigest() != value for path, value in hashes.items()):
            raise ValueError("Replay comparison inputs changed")
        result["report_sha256"] = {name: [hashes[p] for p in getattr(args, name)] for name in DOMAINS}
        publish_file(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
