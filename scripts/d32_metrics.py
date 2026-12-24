"""Export only benchmark scalars, kernel names, timing and non-reversible state digests."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean


def devices(path):
    with path.open() as stream:
        for stamp, *values in csv.reader(stream):
            yield [datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp(), *map(float, values)]


def extract(root, telemetry):
    rows = []
    for file in root.glob("run_records/*/*/events.jsonl"):
        for event in map(json.loads, file.read_text().splitlines()):
            if event["event"] not in ("timing", "update", "checkpoint"):
                continue
            keys = ("event", "step", "at_utc", "valid_targets", "nominal_tokens", "loss_nats_sum",
                    "lr_multiplier", "learning_rates", "fp16_overflows", "gradient_stats",
                    "compiled", "profiled", "step_seconds", "phases_s")
            row = {k: event[k] for k in keys if k in event}
            end = datetime.fromisoformat(row["at_utc"]).timestamp()
            if row["event"] == "update":
                seconds = row["step_seconds"]
                samples = [s for s in telemetry if end-seconds <= s[0] <= end]
                if not samples:
                    raise ValueError("Missing GPU measurements during update")
                valid, nominal = row["valid_targets"], row["nominal_tokens"]
                row.update(samples=len(samples), mean_gpu_percent=mean(s[1] for s in samples),
                           max_device_mib=max(s[2] for s in samples), max_c=max(s[3] for s in samples),
                           mean_watts=mean(s[4] for s in samples), mean_mhz=mean(s[5] for s in samples),
                           input_tps=nominal/seconds, effective_tps=valid/seconds,
                           effective_per_gpu_hour=3600*valid/seconds, ce=row["loss_nats_sum"]/valid)
            if row["event"] == "checkpoint":
                meta = json.loads((root / f"meta_{row['step']:06d}.json").read_bytes())
                row.update(model_config_sha256=meta["model_config_sha256"], val_bpb=meta["val_bpb"],
                           validation=meta["validation_details"], validation_sha256=meta["validation_data_fingerprint"],
                           publication_to_event_seconds=end-meta["checkpoint_saved_wall_time"])
            rows.append(row)
    if not any(row["event"] == "update" for row in rows):
        raise ValueError("No completed update")
    return sorted(rows, key=lambda row: row["at_utc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("gpu", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.root, list(devices(args.gpu))), indent=2, allow_nan=False))
