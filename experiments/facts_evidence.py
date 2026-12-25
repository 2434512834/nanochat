"""Read-only checks for the cloud review. No checkpoints or corpus are written."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch


def resume(root):
    """Keep all non-identical tensor names and byte differences, including signed zero."""
    inputs = {}
    result = []
    for step in range(1, 5):
        diffs = {}
        counts = Counter()

        def compare(key, a, b):
            assert type(a) is type(b), key
            if torch.is_tensor(a):
                assert a.shape == b.shape and a.dtype == b.dtype, key
                counts[key.split("/")[0]] += 1
                x, y = [z.contiguous().reshape(-1).view(torch.uint8) for z in (a, b)]
                if not torch.equal(x, y):
                    diffs[key] = dict(bytes=int((x != y).sum()), max_abs=float((a.double()-b.double()).abs().max()))
            elif isinstance(a, dict):
                assert a.keys() == b.keys(), key
                for k in a:
                    compare(f"{key}/{k}", a[k], b[k])
            elif isinstance(a, (tuple, list)):
                for i, (l, r) in enumerate(zip(a, b, strict=True)):
                    compare(f"{key}/{i}", l, r)
            elif a != b:
                diffs[key] = "value"

        def pair(name):
            values = []
            for side in ("full", "part"):
                f = root/side/name
                inputs[str(f.relative_to(root))] = hashlib.sha256(f.read_bytes()).hexdigest()
                values.append(json.loads(f.read_text()) if f.suffix == ".json" else
                              torch.load(f, weights_only=True, map_location="cpu"))
            return values

        prefix = "base_checkpoints/trajectory/"
        compare("observed", *pair(f"observed-{step}.json"))
        compare("grads", *pair(f"observed-{step}.pt"))
        compare("rng", *(m["loop_state"]["torch_rng_states"] for m in pair(prefix+f"meta_{step:06}.json")))
        compare("optimizer", *(p["optimizer_state_dict"] for p in pair(prefix+f"optim_{step:06}_rank0.pt")))
        compare("model", *(p["model_state_dict"] for p in pair(prefix+f"model_{step:06}.pt")))
        result.append(dict(step=step, tensors=counts, differences=diffs))
    return dict(observations=result, inputs=inputs)


def supervision():
    import pyarrow.parquet as pq
    from nanochat.local_recipe import _plan, check_coverage, distribution
    from nanochat.mix_calibration import calibrate_mixture, sampling_recipe, weighted_index_map
    from .cloud_validation_20261225.diagnose import RustBPETokenizer, BPE, LCCC, tasks

    tok = RustBPETokenizer.from_directory(BPE)
    pool = []

    def append(task, messages, document, source):
        ids, mask = tok.render_conversation(dict(messages=messages))
        assert len(ids) == len(mask) <= 512 and not mask[0] and any(mask)
        key = tasks.digest(ids)
        pool.append(dict(source_id=source, task=task, domain=task, document_id=document, content=key,
                         supervised=sum(mask), inputs=len(ids)-1, sample_id=key, cluster=key))

    train = pq.ParquetFile(LCCC/"train/part-00000.parquet")
    for i, turns in enumerate(next(train.iter_batches(batch_size=512, columns=["turns"]))["turns"].to_pylist()):
        if len(turns) >= 2 and turns[0].strip() and turns[1].strip():
            append("lccc", [dict(role="user", content=turns[0]), dict(role="assistant", content=turns[1])],
                   i, "lccc")
        if len(pool) == 128:
            break
    for row in tasks.generate_split("train", 128, 42)[0]:
        append(row["task"], row["messages"], row["group_id"], "generated")
    pool.sort(key=lambda row: row["task"])
    tokens = Counter()
    for row in pool:
        tokens[row["task"]] += row["supervised"]
    names = sorted(tokens)
    target = dict.fromkeys(names, 1)
    assert len(names) == 7 and set(Counter(r["task"] for r in pool).values()) == {128}
    fingerprint = tasks.digest(pool)
    recipe = sampling_recipe(calibrate_mixture(tokens, target), field="task", source_fingerprint=fingerprint)
    mapping = weighted_index_map([128]*7, names, recipe, source_fingerprint=fingerprint)

    def report(order):
        rows = [pool[i] for i in order]
        stats = distribution(rows)["task"]
        counts = Counter(r["sample_id"] for r in rows)
        docs = {(r["source_id"], r["document_id"]) for r in rows}
        error = max(abs(stats[k]["supervised_share"]-1/7) for k in names)
        return dict(samples=len(rows), unique=len(counts), documents=len(docs), peak=max(counts.values()),
                    error=error, stats=stats, order=order)

    scale = sum(recipe["weights"].values())/7
    trials = []
    for i in range(21):
        weights = {k: 1+(v/scale-1)*i/20 for k, v in recipe["weights"].items()}
        spec = dict(field="task", samples=len(pool), seed=42, weights=weights,
                    caps=dict(sample_id=2, content=2, cluster=2),
                    coverage=dict(min_sample_fraction=.95, min_document_fraction=.95,
                                  supervised_shares=target, max_share_error=.32))
        trial = dict(strength=i/20, spec=spec)
        try:
            order = _plan(pool, spec)
            trial.update(report(order))
            trial["accepted"] = check_coverage(pool, [pool[j] for j in order], spec)
        except ValueError as exc:
            trial["rejection"] = str(exc)
        trials.append(trial)
    feasible = [t for t in trials if "accepted" in t]
    return dict(fingerprint=fingerprint, baseline=report(list(range(len(pool)))), recipe=recipe,
                calibrated=report([128*k+j for k, j in mapping]), trials=trials,
                best=min(feasible, key=lambda t: t["error"], default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--trajectory", type=Path)
    args = parser.parse_args()
    data = resume(args.trajectory) if args.trajectory else supervision()
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
