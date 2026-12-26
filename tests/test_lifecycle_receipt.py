"""Reconciliation contracts only. No process groups or training jobs."""

import json

import pytest

from scripts.lifecycle_receipt import _base, _events, _mid, _sft_bytes, main


def _journal():
    header = {"run_id": "one", "attempt_id": "two", "phase": "sft"}
    entries = [
        {"event": "started"},
        {
            "event": "update",
            "step": 1,
            "nominal_tokens": 8,
            "valid_targets": 3,
            "loss_target_count": 3,
            "loss_nats_sum": 1.5,
            "window_ce": 0.5,
            "committed_targets": 3,
            "processed_input_tokens": 8,
        },
        {"event": "checkpoint", "step": 1},
        {"event": "finished", "step": 1, "nominal_tokens": 8, "status": "complete"},
    ]
    return [dict(row, sequence=i, **header) for i, row in enumerate(entries)], header


def test_budget_reconciliation():
    entries, header = _journal()
    report = _events(entries, header, 1, 8)
    assert report == {
        "updates": 1,
        "nominal_tokens": 8,
        "supervised_tokens": 3,
        "first_loss": 0.5,
        "last_loss": 0.5,
    }


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"event": "update"}),
        (1, {"step": 2}),
        (1, {"loss_target_count": 1}),
        (1, {"valid_targets": 0}),
        (1, {"window_ce": float("nan")}),
        (1, {"attempt_id": "wrong"}),
        (1, {"nominal_tokens": 16}),
        (1, {"committed_targets": 2}),
        (2, {"sequence": 1}),
        (2, {"event": "finished"}),
        (2, {"step": 2}),
        (3, {"status": "budget_stopped"}),
        (3, {"step": 0}),
        (3, {"event": "unpublished"}),
    ],
)
def test_journal_tampering(index, change):
    entries, header = _journal()
    entries[index].update(change)
    with pytest.raises(ValueError):
        _events(entries, header, 1, 8)


def _example():
    policy = {
        "target": 3,
        "train_target": 2,
        "global_windows": 2,
        "min_train_coverage": 0.9,
    }
    stage = {"name": "math", "steps": 1}
    train = {
        "consumed_tokens": 5,
        "supervised_tokens": 3,
        "dataset_coverage": 1.0,
        "repeat_ratio": 0.0,
    }
    replay = {"consumed_tokens": 2, "supervised_tokens": 2}
    budget = {
        "planned_tokens": 3,
        "planned_primary_tokens": 2,
        "global_windows": 2,
        "successful_updates": 1,
        "skipped_updates": 0,
        "accumulation_steps": 2,
        "consumed_tokens": 7,
        "supervised_tokens": 5,
        "masked_tokens": 2,
        "primary_tokens": 3,
        "optimizer_update_tokens": 5,
        "sources": {"train": train, "replay": replay},
    }
    exposure = {
        "sequences": 2,
        "supervised_tokens": 5,
        "input_tokens": 7,
        "corpus/train/supervised_tokens": 3,
        "corpus/train/tokens": 5,
        "corpus/replay/supervised_tokens": 2,
        "corpus/replay/tokens": 2,
    }
    return stage, {"budget": budget, "exposure": exposure}, policy


def test_mid_floors_are_not_exact_caps():
    stage, training, policy = _example()
    assert _mid(stage, training, policy)["supervised"] == 5
    policy["train_target"] = training["budget"]["planned_primary_tokens"] = 4
    with pytest.raises(ValueError, match="budget violated"):
        _mid(stage, training, policy)


@pytest.mark.parametrize(
    "field",
    [
        "consumed_tokens",
        "supervised_tokens",
        "masked_tokens",
        "primary_tokens",
        "successful_updates",
        "accumulation_steps",
        "optimizer_update_tokens",
    ],
)
def test_mid_bad_accounting(field):
    stage, training, policy = _example()
    training["budget"][field] += 1
    with pytest.raises(ValueError):
        _mid(stage, training, policy)


def test_rebinds_actual_parquet_bytes_even_if_mtime_is_restored(tmp_path):
    import hashlib
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    from nanochat import dataloader, dataset

    for split in ("train", "val"):
        folder = tmp_path / split
        folder.mkdir()
        data = pa.table({"text": [split], "turns": [[split, "answer"]]})
        pq.write_table(data, folder / "data.parquet")
    path = str(tmp_path)
    paths = dataset.get_parquet_paths("train", path)
    shards = [(p, dataloader.verified_parquet_sha256(p)) for p in paths]
    value = hashlib.sha256(
        json.dumps(
            [dataloader._dataset_signature(paths), shards], sort_keys=True
        ).encode()
    ).hexdigest()
    config = {"dataset_signature": value}
    validation = dataset.fingerprint_base_validation(path)
    meta = {
        "user_config": {"dataset_path": [path]},
        "dataloader": {"states": [{"config": config}]},
        "validation_protocol": dataset.BASE_VALIDATION_PROTOCOL,
        "validation_data_fingerprint": validation,
    }
    stage = {"args": ["--dataset-path", path]}
    manifest = {
        "data_fingerprints": {
            "validation": validation,
            "train_config_sha256": hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest(),
        }
    }
    assert _base(stage, meta, manifest)["train"] == value
    sft = _sft_bytes(path)
    file = tmp_path / "train/data.parquet"
    stat = file.stat()
    raw = file.read_bytes()
    position = raw.index(b"train")
    file.write_bytes(raw[:position] + b"other" + raw[position + 5 :])
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert _sft_bytes(path) != sft
    with pytest.raises(ValueError, match="BASE train data"):
        _base(stage, meta, manifest)


def test_never_publishes_incomplete_evidence_or_overwrites_previous_receipt(tmp_path):
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    out = tmp_path / "result.json"
    with pytest.raises(ValueError, match="outside"):
        main([str(cycle), "--out", str(cycle / "receipt")])
    with pytest.raises(ValueError, match="Incomplete"):
        main([str(cycle), "--out", str(out)])
    assert not out.exists()
    out.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        main([str(cycle), "--out", str(out)])
    assert out.read_bytes() == b"previous"
