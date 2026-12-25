"""Bounded offline SFT mixtures. Rebuild and verify the plan before admission."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from nanochat.chat_protocol import render_supervised_conversation
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.mix_calibration import normalized_content_hash

FORMAT = "local-sft-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_recipe(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def _source(source, split):
    root = Path(source["path"]).resolve()
    kind = source["kind"]
    if kind == "lccc":
        from tasks.lccc import LCCC
        return LCCC(root, "val" if split == "dev" else split)
    if kind == "reasoning":
        from data.reasoning_corpus import load_split
        return load_split(root, split)
    if kind == "verifiable":
        from data.verifiable_tasks import load_split
        return load_split(root, split, for_training=split == "train")
    if kind == "jsonl":
        file = root / (split + ".jsonl")
        if file.resolve() != file:
            raise ValueError(f"unexpected split link {file}")
        with file.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    raise ValueError(f"unknown source kind {kind}")


def _records(spec, split, tok, capacity):
    records = []
    for src in spec["sources"]:
        data = _source(src, split)
        limit = src.get(split + "_limit", len(data))
        if type(limit) is not int or not 0 < limit <= len(data):
            raise ValueError(f"invalid {split} limit for {src['id']}")
        for i in range(limit):
            row = data[i]
            if row is None or row.get("split", split) != split:
                raise ValueError(f"invalid {split} sample {src['id']}:{i}")
            ids, mask, _ = render_supervised_conversation(tok, row)
            if len(ids) > capacity or not any(mask) or row["messages"][-1]["role"] != "assistant":
                raise ValueError(f"incomplete or overlong {split} sample {src['id']}:{i}")
            content = normalized_content_hash(row)
            label = row.get("task", src.get("task", "conversation"))
            domain = row.get("domain", src.get("domain", src["id"]))
            identity = [src["id"], str(row.get("sample_id", i))]
            cluster = spec.get("clusters", {}).get(content, content)
            if not all(isinstance(x, str) and x for x in (label, domain, cluster)):
                raise ValueError("empty or invalid local mixture label")
            records.append(dict(row, task=label, domain=domain, source_id=src["id"], source_index=i,
                                sample_id=json.dumps(identity, ensure_ascii=False), content=content,
                                cluster=cluster, inputs=len(ids)-1, supervised=sum(mask)))
    return records


def _quotas(rows, spec):
    field = spec["field"]
    total = spec["samples"]
    if field not in ("source_id", "domain", "task") or type(total) is not int or total <= 0:
        raise ValueError("need a positive sample budget and source_id, domain or task")
    weights = {k: Fraction(str(v)) for k, v in spec["weights"].items()}
    if set(weights) != {r[field] for r in rows} or min(weights.values()) < 0 or not sum(weights.values()):
        raise ValueError("weights must cover training labels and have positive mass")
    shares = {k: total * v / sum(weights.values()) for k, v in weights.items()}
    quota = {k: int(v) for k, v in shares.items()}
    for key in sorted(shares, key=lambda k: (quota[k]-shares[k], k))[:total-sum(quota.values())]:
        quota[key] += 1
    return quota


def _plan(rows, spec):
    quota = _quotas(rows, spec)
    field = spec["field"]
    caps = {"sample_id": 1, "content": 1, "cluster": 1, **spec.get("caps", {})}
    if set(caps) != {"sample_id", "content", "cluster"} or any(
            type(v) is not int or v <= 0 for v in caps.values()):
        raise ValueError("invalid exposure caps")
    repeats = spec.get("repeat_limits", {})
    for key, limits in repeats.items():
        if key not in ("source_id", "task") or not set(limits) <= {r[key] for r in rows} or any(
                not 0 <= v <= 1 for v in limits.values()):
            raise ValueError("invalid repeat limits")
    rng = random.Random(spec["seed"])
    pools = defaultdict(list)
    for i, row in enumerate(rows):
        pools[row[field]].append(i)
    counts, used = defaultdict(Counter), Counter()
    order = []
    # Weighted round robin, one shuffled pass per exposure. Retry and prefetch
    # never advance this immutable index, only the checkpointed packer does.
    pending = defaultdict(list)
    for step in range(spec["samples"]):
        key = max((k for k in sorted(quota) if used[k] < quota[k]),
                  key=lambda k: quota[k]*(step+1)-used[k]*spec["samples"])
        for attempt in range(2):
            if not pending[key]:
                pending[key] = pools[key].copy()
                rng.shuffle(pending[key])
            while pending[key]:
                i = pending[key].pop()
                row = rows[i]
                if all(counts[k][row[k]] < cap for k, cap in caps.items()):
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"exposure conflict {key}: requested={quota[key]}, admitted={used[key]}, caps={caps}")
        for k in caps:
            counts[k][row[k]] += 1
        used[key] += 1
        order.append(i)
    return order


def distribution(rows, limits=None):
    result = {}
    for field in ("source_id", "domain", "task"):
        stats, seen = defaultdict(Counter), set()
        for row in rows:
            group = row[field]
            key = group, row["content"]
            stats[group].update(samples=1, inputs=row["inputs"], supervised=row["supervised"],
                                repeated=int(key in seen))
            seen.add(key)
        totals = sum(stats.values(), Counter())
        for k, counts in stats.items():
            counts["repeat_ratio"] = counts["repeated"] / counts["samples"]
            cap = (limits or {}).get(field, {}).get(k, 1)
            if counts["repeat_ratio"] > cap:
                raise ValueError(f"repeat conflict {field}={k}: {counts['repeated']}/{counts['samples']} > {cap}")
            for n in ("samples", "inputs", "supervised"):
                counts[n + "_share"] = counts[n] / totals[n]
        result[field] = dict(stats)
    return result


def committed_distribution(train, indices, capacity, world_size, expected_inputs, expected_targets):
    """Count actual inputs, including EOS used as input before padding or a new BOS.

    A local plan has one lookahead item, no reshuffling and no rejection.
    Each rank commits a prefix of its strided order. Only the last token of
    an exactly full row falls outside the shifted inputs.
    """
    filled = [0]*world_size
    committed = []
    for i in sorted(indices):
        row = train[i]
        rank = i % world_size
        size = row["inputs"]+1
        if filled[rank]+size > capacity:
            filled[rank] = 0
        filled[rank] += size
        committed.append(dict(row, inputs=size-int(filled[rank] == capacity)))
    if (sum(r["inputs"] for r in committed) != expected_inputs or
            sum(r["supervised"] for r in committed) != expected_targets):
        raise ValueError("local mixture disagrees with committed SFT tokens")
    return distribution(committed)


def build(spec, tokenizer, capacity):
    ids = [s["id"] for s in spec["sources"]]
    if not ids or len(ids) != len(set(ids)) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("expected unique local source IDs")
    if type(spec["seed"]) is not int:
        raise ValueError("expected an integer seed")
    train, dev = (_records(spec, split, tokenizer, capacity) for split in ("train", "dev"))
    if len({r["sample_id"] for r in train}) != len(train):
        raise ValueError("duplicate training sample identity")
    for key in ("content", "cluster"):
        if {r[key] for r in train}.intersection(r[key] for r in dev):
            raise ValueError(f"train/dev {key} overlap")
    order = _plan(train, spec)
    selected = [train[i] for i in order]
    plan = dict(format=FORMAT, spec=spec, capacity=capacity, tokenizer=tokenizer_sha256(tokenizer),
                data_sha256=digest([train, dev]), indices=order,
                distribution=distribution(selected, spec.get("repeat_limits")))
    plan["recipe_sha256"] = digest(plan)
    return plan, selected, dev


def replay(recipe, tokenizer, capacity):
    plan, train, dev = build(recipe["spec"], tokenizer, capacity)
    if plan != recipe or digest(plan) != digest(recipe):
        raise ValueError("local recipe, index, tokenizer, capacity or data changed")
    return train, dev


if __name__ == "__main__":
    from nanochat.tokenizer import get_tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("spec")
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-seq-len", type=int, required=True)
    args = parser.parse_args()
    plan, _, _ = build(read_recipe(args.spec), get_tokenizer(), args.max_seq_len + 1)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
