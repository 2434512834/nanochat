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
    pools, train, dev = {}, [], []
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
                train.append(row)
                group = ("group", str(row["group_id"])) if "group_id" in row else ("row", identity)
                if owners.setdefault(group, domain) != domain:
                    raise ValueError("A training group crosses replay domains")
                groups[group].append((cost, item))
            if split == "train":
                pool = [(sum(n for n, _ in group), [r for _, r in group]) for group in groups.values()]
                random.Random(f"{seed}:{domain}").shuffle(pool)
                pools[domain] = pool
    split_guard(train, dev)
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
                coverage=dict(min_supervised_tokens=total, supervised_shares=weights, max_share_error=0),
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
