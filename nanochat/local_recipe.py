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
from nanochat.training_routes.admission import parse_training_row

FORMAT = "local-sft-v1"
FIELDS = ("source_id", "domain", "task", "difficulty")


def uses_difficulty(spec):
    return ("phases" in spec or spec["field"] == "difficulty" or "difficulty" in spec.get("repeat_limits", {})
            or "curriculum" in spec.get("allocation", {}))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_recipe(path, *, snapshot=None):
    if not path:
        return {}
    raw = Path(path).read_bytes()
    if snapshot is not None and snapshot:
        if raw != snapshot["raw"]:
            raise ValueError("SFT recipe changed after offline preflight")
        return snapshot["recipe"]
    recipe = parse_training_row(raw)
    if snapshot is not None:
        snapshot.update(raw=raw, recipe=recipe)
    return recipe


def _source(source, split):
    root = Path(source["path"]).resolve()
    kind = source["kind"]
    if kind == "agent" or "review" in source:
        from nanochat.training_ops.recipe_sources import load_rows
        if kind not in ("agent", "jsonl"):
            raise ValueError("Reviewed local sources require JSONL")
        return load_rows(source, split)
    if kind == "zh":
        from data.zh_skills.publish import training_rows
        return training_rows(source, split)
    if kind == "lccc":
        from tasks.lccc import LCCC
        return LCCC(root, "val" if split == "dev" else split, include_identity=True)
    if kind == "reasoning":
        from data.reasoning_corpus import load_split
        return load_split(root, split)
    if kind == "verifiable":
        from data.verifiable_tasks import load_split
        return load_split(root, split, for_training=split == "train")
    if kind in ("jsonl", "instruction"):
        file = root / (split + ".jsonl")
        if file.resolve() != file:
            raise ValueError(f"unexpected split link {file}")
        with file.open(encoding="utf-8") as stream:
            if kind == "instruction":
                from nanochat.reasoning.instruction_normalization import supervision_rows
                return [row for line in stream for row in supervision_rows(parse_training_row(line))]
            return [parse_training_row(line) for line in stream]
    raise ValueError(f"unknown source kind {kind}")


def _records(spec, split, tok, capacity, rendered, aliases):
    records = []
    for src in spec["sources"]:
        data = _source(src, split)
        limit = src.get(split + "_limit", len(data))
        if type(limit) is not int or not 0 < limit <= len(data):
            raise ValueError(f"invalid {split} limit for {src['id']}")
        for i in range(limit):
            row = data[i]
            if not isinstance(row, dict) or row.get("split", split) != split:
                raise ValueError(f"invalid {split} sample {src['id']}:{i}")
            if src["kind"] == "agent":
                from nanochat.training_ops.recipe_sources import render_agent
                ids, mask, _, stats = render_agent(tok, row)
                row = dict(row, agent_supervision=stats)
            else:
                if "agent_skip" in row or "agent_metadata" in row:
                    raise ValueError("Use kind=agent to bind the scene and mask invalid actions")
                ids, mask, _ = render_supervised_conversation(tok, row)
            if len(ids) > capacity or not any(mask) or row["messages"][-1]["role"] != "assistant":
                raise ValueError(f"incomplete or overlong {split} sample {src['id']}:{i}")
            content = normalized_content_hash(row)
            # Message metadata and multipart text may encode the same training
            # sequence. Share the first content key without changing source rows.
            key = digest(ids)
            canonical = rendered.setdefault(key, aliases.get(content, content))
            if aliases.setdefault(content, canonical) != canonical:
                raise ValueError(f"ambiguous normalized and rendered content at {src['id']}:{i}")
            label = row.get("task", src.get("task", "conversation"))
            domain = row.get("domain", src.get("domain", src["id"]))
            # Reserve an integer ordinal for a split-local fallback. Explicit
            # identifiers, including numeric IDs, remain cross-split strings.
            identity = [src["id"], str(row["sample_id"]) if "sample_id" in row else i]
            if "allocation" in spec:
                row = dict(row, quality_bucket=row.get("quality_bucket", src.get("quality_bucket", "UNKNOWN")),
                           training_stage=src.get("training_stage", "sft"),
                           assistant_tokens=stats["assistant_tokens"] if src["kind"] == "agent" else sum(mask[1:]))
                if not all(isinstance(row[k], str) and row[k] for k in ("quality_bucket", "training_stage")):
                    raise ValueError("Invalid allocation label")
            if not all(isinstance(x, str) and x for x in (label, domain)):
                raise ValueError("empty or invalid local mixture label")
            if uses_difficulty(spec):
                level = row.get("difficulty", src.get("difficulty"))
                if type(level) not in (str, int) or not str(level).strip():
                    raise ValueError(f"missing difficulty for {src['id']}:{i}")
                row = dict(row, difficulty=str(level))
            records.append(dict(row, task=label, domain=domain, source_id=src["id"], source_index=i,
                                sample_id=json.dumps(identity, ensure_ascii=False), content=canonical,
                                inputs=len(ids)-1, supervised=sum(mask)))
    return records


def _quotas(rows, spec):
    field = spec["field"]
    total = spec["samples"]
    if field not in FIELDS or type(total) is not int or total <= 0:
        raise ValueError("need a positive sample budget and source_id, domain, task or difficulty")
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
    unit = spec.get("weight_unit", "samples")
    if unit not in ("samples", "inputs", "supervised"):
        raise ValueError("weight_unit must be samples, inputs or supervised")
    weights = {k: Fraction(str(v)) for k, v in spec["weights"].items()}
    weight_sum = sum(weights.values())
    shares = {k: w / weight_sum for k, w in weights.items() if w}
    charged = Counter()
    caps = {"sample_id": 1, "content": 1, "cluster": 1, **spec.get("caps", {})}
    if set(caps) != {"sample_id", "content", "cluster"} or any(
            type(v) is not int or v <= 0 for v in caps.values()):
        raise ValueError("invalid exposure caps")
    repeats = spec.get("repeat_limits", {})
    for key, limits in repeats.items():
        if key not in FIELDS or not set(limits) <= {r[key] for r in rows} or any(
                type(v) not in (int, float) or not 0 <= v <= 1 for v in limits.values()):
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
        if unit == "samples":
            key = max((k for k in sorted(quota) if used[k] < quota[k]),
                      key=lambda k: quota[k]*(step+1)-used[k]*spec["samples"])
        else:
            # Advance the least served queue in units of its target share.
            key = min(shares, key=lambda k: (charged[k] / shares[k], -shares[k], k))
        for attempt in range(2):
            if not pending[key]:
                pending[key] = pools[key].copy()
                rng.shuffle(pending[key])
            while pending[key]:
                i = pending[key].pop()
                row = rows[i]
                limit = spec.get("source_limits", {}).get(row["source_id"], {}).get("max_exposures")
                if limit is not None and counts["sample_id"][row["sample_id"]] >= limit:
                    continue
                if all(counts[k][row[k]] < cap for k, cap in caps.items()):
                    break
            else:
                continue
            break
        else:
            requested = quota[key] if unit == "samples" else f"another draw ({unit} share={shares[key]})"
            raise ValueError(f"exposure conflict {key}: requested={requested}, admitted={used[key]}, caps={caps}")
        for k in caps:
            counts[k][row[k]] += 1
        used[key] += 1
        if unit != "samples":
            charged[key] += row[unit]
        order.append(i)
    return order


def distribution(rows, limits=None, *, difficulty=False, allocation=False):
    result = {}
    fields = FIELDS if difficulty else FIELDS[:-1]
    if allocation:
        fields += ("quality_bucket", "training_stage")
    for field in fields:
        stats, seen = defaultdict(Counter), set()
        identities = set()
        for row in rows:
            group = row[field]
            key = group, row["content"]
            stats[group].update(samples=1, inputs=row["inputs"], supervised=row["supervised"],
                                repeated=int(key in seen))
            seen.add(key)
            if allocation:
                identity = group, row["sample_id"]
                stats[group].update(unique_samples=int(identity not in identities),
                                    assistant_tokens=row["assistant_tokens"])
                identities.add(identity)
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


def committed_distribution(train, indices, capacity, world_size, expected_inputs, expected_targets, *,
                           difficulty=False, allocation=False):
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
    return distribution(committed, difficulty=difficulty, allocation=allocation)


def check_coverage(pool, selected, spec):
    """Check realized integer quotas, not continuous calibration estimates."""
    limits = spec["coverage"]
    if not isinstance(limits, dict) or not limits or set(limits) - {
            "min_sample_fraction", "min_document_fraction", "supervised_shares", "max_share_error",
            "min_supervised_tokens"}:
        raise ValueError("invalid coverage constraints")

    def fraction(value):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("coverage fractions must be in [0,1]")
        return Fraction(str(value))

    report = {}
    if "min_supervised_tokens" in limits:
        floor = limits["min_supervised_tokens"]
        total = sum(row["supervised"] for row in selected)
        if type(floor) is not int or not 0 < floor <= total:
            raise ValueError(f"invalid or insufficient supervision budget: {total} targets for {floor}")
        report["supervised_tokens"] = total
    for field in ("sample", "document"):
        option = f"min_{field}_fraction"
        if option not in limits:
            continue
        key = field + "_id"
        if any(type(row.get(key)) not in (str, int) or not str(row[key]).strip() for row in pool):
            raise ValueError(f"coverage requires explicit {key} for all training rows")
        def count(rows):
            return len({(row["source_id"], str(row[key])) for row in rows})
        available, used = count(pool), count(selected)
        if Fraction(used, available) < fraction(limits[option]):
            raise ValueError(f"{field} coverage {used}/{available} below {limits[option]}")
        report[field] = dict(available=available, used=used, fraction=used/available)
    if "supervised_shares" in limits or "max_share_error" in limits:
        targets = limits.get("supervised_shares")
        if not isinstance(targets, dict) or set(targets) != set(spec["weights"]):
            raise ValueError("supervised_shares must cover all mixture labels")
        shares = {k: fraction(v) for k, v in targets.items()}
        total = sum(shares.values())
        if not total:
            raise ValueError("empty supervision target")
        tolerance = fraction(limits.get("max_share_error"))
        counts = Counter()
        for row in selected:
            counts[row[spec["field"]]] += row["supervised"]
        for name, target in shares.items():
            error = abs(Fraction(counts[name], counts.total()) - target/total)
            if error > tolerance:
                raise ValueError(f"supervised share error for {name}: {float(error)} exceeds {float(tolerance)}")
        report["supervised"] = dict(counts)
    return report


def build(spec, tokenizer, capacity):
    from nanochat.training_ops import mixture
    ids = [s["id"] for s in spec["sources"]]
    if not ids or len(ids) != len(set(ids)) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("expected unique local source IDs")
    if type(spec["seed"]) is not int:
        raise ValueError("expected an integer seed")
    extended = "allocation" in spec
    if not extended and any(s["kind"] == "agent" or "review" in s for s in spec["sources"]):
        raise ValueError("Agent and reviewed sources require an explicit finite allocation")
    frozen = mixture.source_files(spec) if mixture.enabled(spec) else None
    rendered, aliases = {}, {}
    train, dev = (_records(spec, split, tokenizer, capacity, rendered, aliases)
                  for split in ("train", "dev"))
    if any(src["kind"] == "instruction" for src in spec["sources"]):
        from nanochat.reasoning.instruction_normalization import validate_partitions
        validate_partitions(train, dev)
    if len({r["sample_id"] for r in train}) != len(train):
        raise ValueError("duplicate training sample identity")
    # A cluster annotation may be attached to any spelling of the same input.
    clusters = {}
    for raw, cluster in spec.get("clusters", {}).items():
        if raw not in aliases:
            continue
        if not isinstance(cluster, str) or not cluster:
            raise ValueError("empty or invalid local mixture cluster")
        if clusters.setdefault(aliases[raw], cluster) != cluster:
            raise ValueError("conflicting clusters for identical rendered content")
    for split in (train, dev):
        for row in split:
            row["cluster"] = clusters.get(row["content"], row["content"])
    for key in ("content", "cluster"):
        if {r[key] for r in train}.intersection(r[key] for r in dev):
            raise ValueError(f"train/dev {key} overlap")
    phase_stats = None
    if extended:
        from nanochat.training_ops.allocation import allocate
        from nanochat.training_ops.recipe_sources import split_guard
        split_guard(train, dev)
        order, allocation, spec = allocate(train, spec)
    elif "phases" in spec:
        from nanochat.training_routes.zh_curriculum import group_order
        order, phase_stats = group_order(train, spec)
        if "samples" in spec and spec["samples"] != len(order):
            raise ValueError("Grouped curriculum sample count changed")
        spec = dict(spec, samples=len(order))
    else:
        order = _plan(train, spec)
    selected = [train[i] for i in order]
    plan = dict(format=FORMAT, spec=spec, capacity=capacity, tokenizer=tokenizer_sha256(tokenizer),
                data_sha256=digest([train, dev]), indices=order,
                distribution=distribution(selected, spec.get("repeat_limits"), difficulty=uses_difficulty(spec),
                                          allocation=extended))
    if extended:
        plan["allocation"] = allocation
        for field, groups in plan["distribution"].items():
            sizes = Counter(r[field] for r in train)
            for key, group in groups.items():
                group["available_samples"] = sizes[key]
    if phase_stats is not None:
        plan["phase_stats"] = phase_stats
    if "coverage" in spec:
        plan["coverage"] = check_coverage(train, selected, spec)
    if frozen is not None:
        plan["source_audit"] = mixture.audit(plan, train, selected, dev, frozen)
        if frozen != mixture.source_files(spec):
            raise ValueError("Local source bytes changed during mixture construction")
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
