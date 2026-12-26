"""Read-only, single-process reconciliation of a completed scripts.lifecycle_smoke directory."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from nanochat.training_routes.admission import read_jsonl_snapshot
from nanochat.training_routes.budgets import integer
from scripts.validation.training import _exact, _require
from scripts.validation.training_evidence import _positive, _read, _stages, audit_cycle


def _option(stage, flag):
    args = stage["args"]
    (i,) = [i for i, arg in enumerate(args) if arg.partition("=")[0] == flag]
    arg, sep, value = args[i].partition("=")
    if not sep:
        value = args[i + 1]
    _require(value and not value.startswith("--"), f"Missing {arg}")
    return value


def _snapshot(directory):
    """Pin every artifact used here, including checkpoints outside the event journals."""
    from scripts.tok_train import file_record

    files = {}
    for path in sorted(directory.rglob("*")):
        _require(not path.is_symlink(), "Unexpected link in lifecycle evidence")
        if (
            path.suffix in (".json", ".jsonl", ".pt", ".parquet", ".gz")
            and path.is_file()
        ):
            files[path.relative_to(directory).as_posix()] = file_record(path)
    return files


def _tokenizer(root, stage):
    from scripts import tok_train as tok

    directory = root / "tokenizer"
    manifest = _read(directory / "training_manifest.json")
    policy = manifest["sampling_policy"]
    tok._matching_manifest(directory, policy, tok.canonical_sha256(policy))
    paths, stamps, inputs = tok.sampling_inputs([_option(stage, "--dataset-path")])
    for k, v in inputs.items():
        _exact(policy[k], v, k)
    for name, default in (
        ("vocab_size", None),
        ("max_chars", None),
        ("seed", 42),
        ("doc_cap", 10000),
    ):
        _exact(policy[name], integer(stage, name.replace("_", "-"), default), name)
    stats = tok.sample_stats()
    for _ in tok.text_iterator(
        paths,
        policy["quota_budgets"],
        stats,
        seed=policy["seed"],
        doc_cap=policy["doc_cap"],
        max_chars=policy["max_chars"],
        quota_field=policy["quota_field"],
    ):
        pass
    tok._check_shard_stamps(paths, stamps)
    _exact(
        stats["stream_digest"].hexdigest(),
        manifest["sampled_text_stream_sha256"],
        "tokenizer stream",
    )
    for field in ("documents", "characters", "utf8_bytes"):
        _exact(stats[field], manifest["sampled"][field], "tokenizer " + field)
    return {
        "tokenizer": manifest["tokenizer_snapshot_sha256"],
        "stream": manifest["sampled_text_stream_sha256"],
        "characters": stats["characters"],
        "shards": len(paths),
    }


def _base(stage, meta, manifest):
    from nanochat import dataloader
    from nanochat.dataset import fingerprint_base_validation, get_parquet_paths

    dataset = [_option(stage, "--dataset-path")]
    _exact(dataset, meta["user_config"]["dataset_path"], "BASE path")
    config = meta["dataloader"]["states"][0]["config"]
    hashes = manifest["data_fingerprints"]
    signature = sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()
    _exact(signature, hashes["train_config_sha256"], "BASE loader")
    validation = fingerprint_base_validation(dataset, checkpoint_metadata=meta)
    _exact(validation, hashes["validation"], "BASE validation")
    paths = get_parquet_paths("train", dataset)
    # Match the native loader's ordered signature, including bytes for unmanifested shards.
    binding = dataloader._dataset_signature(paths)
    manifests, verified = dataloader._verified_dataset_manifests(paths, dataset)
    others = [Path(p).resolve() for p in paths if Path(p).resolve() not in verified]
    for values in (
        manifests,
        [(str(p), dataloader.verified_parquet_sha256(p)) for p in others],
    ):
        if values:
            binding = sha256(
                json.dumps([binding, values], sort_keys=True).encode()
            ).hexdigest()
    _exact(binding, config["dataset_signature"], "BASE train data")
    return {"train": binding, "validation": validation}


def _sft_bytes(root):
    """Reconstruct chat_sft.training_data_fingerprint for the smoke's two LCCC splits."""
    from tasks.lccc import LCCC

    root = Path(root).resolve()
    digest = sha256()
    paths = {
        Path(p) for split in ("train", "val") for p, _ in LCCC(root, split)._groups
    }
    for path in sorted(paths):
        name = str(path.resolve().relative_to(root)).encode()
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _events(events, manifest, steps, batch):
    from scripts.validation.stability import examine

    stage = manifest["phase"]
    targets = updates = slots = 0
    saved = False
    losses = []
    _require(events and events[-1]["event"] == "finished", "Incomplete training events")
    _positive(steps, "steps")
    _positive(batch, "batch")
    for i, event in enumerate(events):
        for key in ("phase", "run_id", "attempt_id"):
            _exact(event[key], manifest[key], key)
        _exact(event["sequence"], i, "event sequence")
        kind = event["event"]
        _require(
            (kind == "started") == (i == 0)
            and (kind == "finished") == (i == len(events) - 1)
            and kind not in ("error", "failed", "exception", "oom", "resumed"),
            "Invalid attempt boundary",
        )
        if kind == "checkpoint":
            _exact(event["step"], updates, "checkpoint step")
            saved = updates == steps
        if kind != "update":
            continue
        updates += 1
        _exact(event["step"], updates, "committed step")
        _exact(event["nominal_tokens"], batch, "fixed-step token budget")
        slots += batch
        n = _positive(event["valid_targets"], "supervised tokens")
        targets += n
        if stage == "base":
            losses.append(examine(event))
        else:
            _exact(n, event["loss_target_count"], "SFT loss denominator")
            _exact(targets, event["committed_targets"], "SFT running targets")
            _exact(slots, event["processed_input_tokens"], "SFT running slots")
            ce = event["window_ce"]
            _require(
                type(ce) in (int, float)
                and math.isfinite(ce)
                and ce >= 0
                and n <= batch
                and math.isclose(ce, event["loss_nats_sum"] / n, rel_tol=1e-6),
                "Invalid SFT cross entropy",
            )
            losses.append(ce)
    terminal = events[-1]
    _require(
        saved and updates == steps and terminal["status"] == "complete",
        "Incomplete attempt",
    )
    _exact(terminal["step"], steps, "terminal step")
    _exact(terminal["nominal_tokens"], slots, "terminal slots")
    return {
        "updates": updates,
        "nominal_tokens": slots,
        "supervised_tokens": targets,
        "first_loss": losses[0],
        "last_loss": losses[-1],
    }


def _direct(root, stage, entry, parent):
    from scripts.training_result import _completed_checkpoint

    folder, mode = Path(entry["dir"]), entry["mode"]
    step, meta, finished = _completed_checkpoint(root, folder.name, mode)
    _exact(
        (entry["step"], entry["checkpoint_id"]),
        (step, meta["checkpoint_id"]),
        "final checkpoint",
    )
    identity = meta["run_identity"]
    logs = folder / "run_records" / identity["run_id"] / identity["attempt_id"]
    manifest = _read(logs / "manifest.json")
    for name in ("run_id", "attempt_id"):
        _exact(manifest[name], identity[name], name)
    _exact(manifest["phase"], mode, "stage")
    _exact(manifest["tokenizer_sha256"], meta["tokenizer"]["sha256"], "run tokenizer")
    _require(
        manifest["source_fingerprint"] and (logs / "source.tar.gz").is_file(),
        "Missing source evidence",
    )
    config = manifest["effective_config"]
    batch = _positive(integer(stage, "total-batch-size"), "batch")
    _exact(config["total_batch_size"], batch, "batch")
    _exact(config["num_iterations"], step, "scheduled steps")
    _exact(config["world_size"], 1, "single process")
    _exact(config["max_seq_len"], integer(stage, "max-seq-len"), "context")
    raw = (logs / "events.jsonl").read_bytes()
    _require(raw.endswith(b"\n"), "Unterminated log")
    events = list(read_jsonl_snapshot(raw, logs))
    for event in events:
        if event["event"] == "checkpoint":
            _exact(event["checkpoint_dir"], entry["dir"], "checkpoint folder")
    counts = _events(events, manifest, step, batch)
    _exact(finished, events[-1], "terminal record")
    if mode == "base":
        _require(
            parent is None and manifest["source_checkpoint"] is None,
            "Unexpected BASE parent",
        )
        data = _base(stage, meta, manifest)
        totals = meta["loop_state"]["cumulative_data_metrics"]
        _exact(totals["input_tokens"], counts["nominal_tokens"], "BASE slots")
        _exact(meta["training_schedule"]["total_batch_size"], batch, "BASE batch")
        _exact(finished["total_batch_size"], batch, "BASE final batch")
        _exact(finished["attempt_updates"], step, "BASE updates")
        counts["final_evaluation_complete"] = finished["final_evaluation_complete"]
    else:
        expected = {
            "checkpoint_dir": parent["dir"],
            "step": parent["step"],
            "checkpoint_id": parent["checkpoint_id"],
        }
        _exact(manifest["source_checkpoint"], expected, "SFT parent")
        state, totals = meta["sft_resume"], meta["sft_tokens"]
        _exact(state["config"]["total_batch_size"], batch, "SFT batch")
        path = _option(stage, "--sft-dataset-path")
        _exact(path, state["config"]["sft_dataset_path"], "SFT path")
        fingerprint = _sft_bytes(path)
        _exact(fingerprint, state["data_fingerprint"], "SFT data")
        _exact(fingerprint, manifest["data_fingerprints"]["sft_source"], "SFT manifest")
        data = {"source": fingerprint}
        _exact(totals["processed_input_slots"], counts["nominal_tokens"], "SFT slots")
        _exact(
            totals["input_tokens"] + totals["padding_input_tokens"],
            counts["nominal_tokens"],
            "SFT padding",
        )
        for field in (
            "committed_examples",
            "committed_targets",
            "processed_input_tokens",
        ):
            _exact(finished[field], state[field], "SFT " + field)
        _require(state["rng_lineage_verified"] is True, "Unverified SFT RNG lineage")
    field = "supervised_tokens" if mode == "base" else "supervised_targets"
    _exact(totals[field], counts["supervised_tokens"], "supervision totals")
    return dict(
        **counts, data=data, identity=identity, source=manifest["source_fingerprint"]
    )


def _mid(stage, training, policy):
    b, exposure = training["budget"], training["exposure"]
    sources = b["sources"]
    _exact(b["planned_tokens"], policy["target"], "MID supervision floor")
    _exact(b["planned_primary_tokens"], policy["train_target"], "MID primary floor")
    _exact(b["global_windows"], policy["global_windows"], "MID windows")
    _exact(
        b["accumulation_steps"],
        policy["global_windows"],
        "MID single-process accumulation",
    )
    _exact(b["skipped_updates"], 0, "MID skipped updates")
    _exact(b["successful_updates"], stage["steps"], "MID updates")
    _exact(
        exposure["sequences"],
        stage["steps"] * policy["global_windows"],
        "MID sequences",
    )
    for name, source in sources.items():
        consumed, labels = source["consumed_tokens"], source["supervised_tokens"]
        _require(
            type(consumed) is int and type(labels) is int and 0 <= labels <= consumed,
            "Invalid source supervision",
        )
        _exact(exposure[f"corpus/{name}/supervised_tokens"], labels, "domain targets")
        _exact(exposure[f"corpus/{name}/tokens"], consumed, "domain tokens")
    for field, metric in (
        ("consumed_tokens", "input_tokens"),
        ("supervised_tokens", "supervised_tokens"),
    ):
        count = _positive(b[field], field)
        _exact(count, exposure[metric], metric)
        _exact(count, sum(row[field] for row in sources.values()), "source " + field)
    _exact(
        b["consumed_tokens"] - b["supervised_tokens"], b["masked_tokens"], "MID masking"
    )
    _exact(b["optimizer_update_tokens"], b["supervised_tokens"], "MID update targets")
    _exact(
        b["primary_tokens"], sources["train"]["supervised_tokens"], "MID primary tokens"
    )
    train = sources["train"]
    _require(
        b["masked_tokens"] >= 0
        and b["supervised_tokens"] >= policy["target"]
        and b["primary_tokens"] >= policy["train_target"]
        and 1 >= train["dataset_coverage"] >= policy["min_train_coverage"]
        and 0 <= train["repeat_ratio"] <= policy.get("max_train_repeat_ratio", 1),
        "MID budget violated",
    )
    return {
        "name": stage["name"],
        "floor": policy["target"],
        "supervised": b["supervised_tokens"],
        "primary": b["primary_tokens"],
        "consumed": b["consumed_tokens"],
        "masked": b["masked_tokens"],
        "coverage": train["dataset_coverage"],
    }


def reconcile(directory):
    import torch

    from nanochat.checkpoint_manager import build_model

    directory = Path(directory).resolve(strict=True)
    root = directory / "run"
    _require(
        (directory / "wiring.json").is_file() and (root / "plan.json").is_file(),
        "Incomplete lifecycle evidence",
    )
    files = _snapshot(directory)
    plan = _read(root / "plan.json")
    _exact(plan, _read(directory / "spec.json"), "frozen plan")
    _require(
        [s["mode"] for s in plan["stages"]]
        == ["tokenizer", "base", "indexer", "sft", "cold_start", "distill", "dpo"]
        and all(
            s.get("processes", 1) == 1 for s in [*plan["stages"], plan["mid_training"]]
        )
        and "post_training_loop" not in plan,
        "Expected a lifecycle_smoke diagnostic",
    )
    _exact(plan["run_dir"], str(root), "run directory")
    stages = _stages(plan)
    wiring = _read(directory / "wiring.json")
    _require(
        wiring["diagnostic_only"] is True
        and len(stages) == len(wiring["stages"]) + 1 == 14,
        "Incomplete diagnostic",
    )
    expected = {f"decision-{i}.json" for i in range(1, len(stages))}
    _exact(
        expected, {p.name for p in root.glob("decision-*.json")}, "promotion decisions"
    )
    tokenizer = _tokenizer(root, stages[0])
    audit = audit_cycle(root, ["tokenizer", "base", "mid", "sft", "evaluation"])
    _require(not audit["missing_stages"], "Missing stages")
    rows, mid, direct = [], [], {}
    parent = None
    chain = zip(stages[1:], audit["checkpoints"], wiring["stages"], strict=True)
    for i, (stage, verified, recorded) in enumerate(chain, 1):
        entry = _read(root / f"decision-{i}.json")["candidate"]
        meta = _read(Path(entry["dir"]) / f"meta_{entry['step']:06d}.json")
        mode = entry["mode"]
        name = entry.get("name", mode)
        _exact(
            meta["tokenizer"]["sha256"], tokenizer["tokenizer"], "tokenizer ancestry"
        )
        _exact(
            meta["optimizer_ranks"],
            [] if mode == "indexer" else [0],
            "optimizer shards",
        )
        expected = {
            "name": name,
            "changed_tensors": verified["changed_tensors"],
            "checkpoint_id": entry["checkpoint_id"],
            "scores": entry["scores"],
        }
        _exact(recorded, expected, f"wiring stage {i}")
        if mode in ("base", "sft"):
            direct[mode] = _direct(root, stage, entry, parent)
        elif mode != "indexer":
            training = meta["stage_training"]
            source = {
                "checkpoint_dir": parent["dir"],
                "step": parent["step"],
                "checkpoint_id": parent["checkpoint_id"],
            }
            _exact(training["source"], source, "native source")
            if stage.get("mid"):
                policy = plan["mid_training"]["supervision_budget"][name]
                mid.append(_mid(stage, training, policy))
            else:
                for split in ("train", "validation"):
                    _exact(
                        _option(stage, "--" + split),
                        training["inputs"][split]["path"],
                        "native input",
                    )
        rows.append(
            dict(
                **expected,
                step=entry["step"],
                parent=parent["checkpoint_id"] if parent else None,
                optimizer_shards=meta["optimizer_ranks"],
            )
        )
        parent = entry
    model, tok, _ = build_model(
        Path(parent["dir"]), parent["step"], torch.device("cpu"), "eval"
    )
    ids = tok.render_next_turn("X")
    _exact(
        wiring["generated"],
        list(model.generate(ids, max_tokens=4, temperature=0)),
        "generation replay",
    )
    _exact(_snapshot(directory), files, "evidence changed during verification")
    return dict(
        version=1,
        diagnostic_only=True,
        status=audit["status"],
        limitations=audit["reason"],
        source=str(directory),
        evidence=files,
        tokenizer=tokenizer,
        stages=rows,
        mid=mid,
        **direct,
        generated=wiring["generated"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.out
    _require(
        not target.resolve().is_relative_to(args.directory.resolve()),
        "Receipt must be outside the run",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"), TemporaryDirectory(dir=target.parent) as tmp:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        report = reconcile(args.directory)
        path = Path(tmp) / "receipt"
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf8",
        )
        path.rename(target)
    print(
        json.dumps(
            {
                "status": report["status"],
                "stages": len(report["stages"]),
                "receipt": str(target),
            }
        )
    )


if __name__ == "__main__":
    main()
