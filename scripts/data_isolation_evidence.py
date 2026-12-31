"""Collect reproducible evidence for the small LCCC data isolation acceptance run."""

import argparse
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from data.parquet.quality import _character_shingles, sha256_file


STAGES = {
    "base": ("base_checkpoints/lccc", 100),
    "cpt": ("cpt_checkpoints/lccc-cpt-verified", 20),
    "sft": ("chatsft_checkpoints/lccc-sft-verified", 30),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def verify_cpt_projection(audit, inputs):
    """The real CPT fixture must consist of the exact approved BASE rows."""
    import pyarrow.parquet as pq
    from nanochat.lifecycle_isolation import _rows

    fields = ("text", "source_document_id", "dataset_id", "dataset_revision", "source_id", "sample_id", "group_id")
    counts = {}
    for split, label in (("train", "train"), ("val", "validation")):
        shards = [row for row in audit["corpus"]["shards"] if row["split"] == split]
        source = Path(inputs[label]["path"])
        if sha256_file(source) != inputs[label]["sha256"]:
            raise ValueError(f"CPT {label} changed after training")
        originals = (row for shard in shards for row in _rows(shard["path"], fields))
        with source.open(encoding="utf-8") as stream:
            for expected, line in zip(originals, stream, strict=True):
                if json.loads(line) != {**expected, "split": split}:
                    raise ValueError(f"CPT {label} contains a row outside its admitted partition")
        counts[split] = sum(pq.read_metadata(shard["path"]).num_rows for shard in shards)
    return {"status": "PASS", "documents": counts, "method": "exact-row-projection"}


def location(work, stage):
    path, step = STAGES[stage]
    return work / "campaign" / path, step


def metadata(directory, step):
    return read(directory / f"meta_{step:06d}.json")


def verify_resume(work):
    from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
    from scripts.accept_lccc_resume import compare_state

    base, step = location(work, "base")
    replay = work / "replay" / STAGES["base"][0]
    fields = ("dataloader", "training_data_identity", "model_config_sha256", "training_schedule")

    def policy(saved):
        value = dict(saved["training_policy"])
        # Fresh-process diagnostics have their own timestamps and report filenames.
        preflight = value.pop("attention_preflight", {})
        value["attention_preflight"] = {key: item for key, item in preflight.items()
                                        if key not in {"timestamp", "file"}}
        return value

    results = {}
    for boundary in (50, step):
        left, left_opt, left_meta, _ = load_checkpoint_with_tokenizer(base, boundary, "cpu", load_optimizer=True)
        right, right_opt, right_meta, _ = load_checkpoint_with_tokenizer(replay, boundary, "cpu", load_optimizer=True)
        comparison = {
            "weights": compare_state(left, right),
            "optimizer_rank_0": compare_state(left_opt, right_opt),
            "checkpoint_fields": {field: left_meta[field] == right_meta[field] for field in fields},
            "tokenizer_sha256": left_meta["tokenizer"]["sha256"] == right_meta["tokenizer"]["sha256"],
            "rng": left_meta["loop_state"]["torch_rng_states"] == right_meta["loop_state"]["torch_rng_states"],
        }
        comparison["checkpoint_fields"]["training_policy"] = policy(left_meta) == policy(right_meta)
        if boundary == step:
            for key in ("validation_details", "val_bpb"):
                comparison["checkpoint_fields"][key] = left_meta[key] == right_meta[key]
        results[str(boundary)] = comparison
    passed = all(row["weights"]["bitwise_equal"] and row["optimizer_rank_0"]["bitwise_equal"]
                 and all(row["checkpoint_fields"].values()) and row["tokenizer_sha256"] and row["rng"]
                 for row in results.values())
    write(work / "resume_comparison.json", {"status": "PASS" if passed else "FAIL", "steps": results,
                                           "nonsemantic_fields_excluded": ["attention_preflight.timestamp",
                                                                           "attention_preflight.file"]})
    if not passed:
        raise ValueError("Resumed checkpoint differs from the uninterrupted trajectory")


def verify_cache(work):
    def content(batch):
        return {key: batch[key] for key in ("sha256", "packed_refs", "supervised_targets",
                                             "unique_document_ids", "packing_algorithm", "dataloader_version")}

    runs = {mode: read(work / f"cache-{mode}.jsonl") for mode in ("off", "miss", "hit", "resume")}
    traces = {mode: [content(row) for row in trace["batches"]] for mode, trace in runs.items()}
    comparisons = {
        "cache_cold": len(traces["off"]) == 5 and traces["off"] == traces["miss"],
        "cache_hot": traces["off"] == traces["hit"],
        "resume_replays_batch_2": traces["off"][2:4] == traces["resume"],
        "cache_populated": runs["miss"]["cache_entries"] > 0,
    }
    passed = all(comparisons.values())
    result = {"status": "PASS" if passed else "FAIL", "comparisons": comparisons,
              "batch_sha256": {mode: [batch["sha256"] for batch in rows] for mode, rows in traces.items()},
              "cache_entries": {mode: run["cache_entries"] for mode, run in runs.items()}}
    write(work / "cache_comparison.json", result)
    if not passed:
        raise ValueError("Persistent cache altered the deterministic batches")


def freeze(work):
    from nanochat.dataset_isolation import audit_split_isolation
    from nanochat.lifecycle_isolation import bind_report

    directory, step = location(work, "base")
    final = read(directory / "labels.json")["final"]
    saved = metadata(directory, step)
    data_identity = saved["training_data_identity"]["lifecycle"]
    if final != {"step": step, "checkpoint_id": saved["checkpoint_id"]}:
        raise ValueError("Frozen Test requires the preselected final BASE checkpoint")
    audit = work / "admission/split_isolation_report.json"
    bound = bind_report(audit, audit_split_isolation(work / "dataset", check_text=False))
    if data_identity["dataset"] != bound:
        raise ValueError("Frozen BASE was admitted against a different split report")
    result = {**final, "source": "base", "model_tag": "lccc",
              "selection": "final BASE step fixed before training, validation only",
              "validation_bpb": saved["val_bpb"],
              "report_sha256": sha256_file(audit), "tokenizer_sha256": saved["tokenizer"]["sha256"]}
    target = work / "frozen_checkpoint.json"
    if target.exists():
        if read(target) != result:
            raise ValueError("A different checkpoint has already been frozen")
    else:
        write(target, result, exclusive=True)


def minhash_diagnostic(work):
    """Compare LSH candidates to brute-force Jaccard on the audited small corpus."""
    import numpy as np
    import pyarrow.parquet as pq
    from nanochat.dataset_isolation import audit_split_isolation
    from nanochat.lifecycle_isolation import bind_report

    report_path = work / "admission/split_isolation_report.json"
    inventory = audit_split_isolation(work / "dataset", check_text=False)
    bind_report(report_path, inventory)
    near = read(work / "admission/near_duplicate_report.json")
    threshold = Fraction(str(near["threshold"]))
    seed, bands, band_width = 42, 14, 8
    modulus = 4_294_967_291
    rng = random.Random(seed)
    a = np.array([rng.randrange(1, modulus) for _ in range(bands * band_width)], dtype=np.uint64)
    b = np.array([rng.randrange(modulus) for _ in range(bands * band_width)], dtype=np.uint64)

    def compare(rows):
        vocabulary = {value: index for index, value in enumerate(sorted(set().union(*(s for _, s in rows))))}
        buckets = defaultdict(list)
        candidates, exact = set(), set()
        for i, (split, features) in enumerate(rows):
            feature_ids = np.array([vocabulary[value] for value in features], dtype=np.uint64)
            signature = ((feature_ids[:, None] * a + b) % modulus).min(axis=0)
            for band, values in enumerate(signature.reshape(bands, band_width)):
                group = buckets[(band, values.tobytes())]
                candidates.update((j, i) for j in group if rows[j][0] != split)
                group.append(i)
            for j, (other_split, other) in enumerate(rows[:i]):
                if split == other_split or min(len(features), len(other)) < threshold * max(len(features), len(other)):
                    continue
                intersection = len(features & other)
                union = len(features) + len(other) - intersection
                if intersection * threshold.denominator >= union * threshold.numerator:
                    exact.add((j, i))
        return {"documents": len(rows), "lsh_candidates": len(candidates), "exact_pairs": len(exact),
                "recovered_exact_pairs": len(candidates & exact),
                "missed_exact_pairs": len(exact - candidates), "false_candidates": len(candidates - exact)}

    rows = []
    for shard in inventory["shards"]:
        with pq.ParquetFile(shard["path"]) as reader:
            for batch in reader.iter_batches(columns=["text"], batch_size=256):
                for text in batch.column(0).to_pylist():
                    if len(rows) >= 2000 or len(text) > near["max_chars"]:
                        raise ValueError("MinHash diagnostic exceeded its small-corpus limits")
                    if len(text) >= near["min_chars"]:
                        rows.append((shard["split"], _character_shingles(text)))
    if audit_split_isolation(work / "dataset", check_text=False)["shards"] != inventory["shards"]:
        raise ValueError("Dataset changed during MinHash diagnostic")
    corpus = compare(rows)
    original = "".join(chr(0x4e00 + index) for index in range(160))
    edited = original[:80] + "新" + original[81:]
    controlled = compare([("train", _character_shingles(original)),
                          ("test", _character_shingles(edited)),
                          ("val", _character_shingles(original[:40]))])
    passed = corpus["exact_pairs"] == near["candidate_pairs"] and controlled["exact_pairs"] == 1
    result = {"status": "PASS" if passed else "FAIL", "method": "affine-minhash-candidate-diagnostic-v1",
              "seed": seed, "bands": bands, "hashes_per_band": band_width, "threshold": float(threshold),
              "verified_corpus": corpus, "controlled_near_and_containment": controlled,
              "admission_authority": "deterministic full scan"}
    write(work / "minhash_comparison.json", result)
    if not passed:
        raise ValueError("The deterministic Jaccard reference did not reproduce the expected evidence")


def event_traces(work, stages):
    for stage, (directory, _, saved) in stages.items():
        identity = saved.get("run_identity")
        if identity:
            path = directory / "run_records" / identity["run_id"] / identity["attempt_id"] / "events.jsonl"
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["event"] in ("update", "finished"):
                        yield {"stage": stage, **row}
        elif stage == "cpt":
            with (work / "logs/cpt-bf16.log").open(encoding="utf-8") as stream:
                for line in stream:
                    if line.startswith('{"event": "update"'):
                        yield {"stage": stage, **json.loads(line)}


def statuses(work):
    choices = {"resume": "resume_comparison.json", "cache": "cache_comparison.json",
               "near_duplicates": "admission/near_duplicate_report.json",
               "minhash_diagnostic": "minhash_comparison.json", "regressions": "test_results.json"}
    outcomes = {}
    for key, filename in choices.items():
        path = work / filename
        outcomes[key] = read(path)["status"] if path.is_file() else "NOT_VERIFIED"
    for key, log in (("fla", "fla-verify"), ("fa2", "fa2-install"), ("strict_rejection", "strict-negative"),
                     ("gpu_regressions", "gpu-regression"), ("fla_training_route", "fla-training-route"),
                     ("strict_indexer", "strict-indexer-smoke")):
        status = work / "logs" / f"{log}.exit"
        outcomes[key] = ("PASS" if status.read_text().strip() == "0" else "FAIL") if status.exists() else "NOT_VERIFIED"
    return outcomes


def test_counts(path):
    root = ET.parse(path).getroot()
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    return {"status": "FAIL" if counts["failures"] or counts["errors"] else "PASS",
            **counts, "report": str(path)}


def collect(work):
    import torch
    from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
    from scripts.training_cycle import sft_evaluation_complete

    stage_meta = {stage: (*location(work, stage), metadata(*location(work, stage))) for stage in STAGES}
    audit = read(work / "admission/split_isolation_report.json")
    tokenizer = read(work / "tokenizer/training_manifest.json")
    from nanochat.dataset_isolation import audit_split_isolation
    from nanochat.lifecycle_isolation import bind_report
    bind_report(work / "admission/split_isolation_report.json",
                audit_split_isolation(work / "dataset", check_text=False))
    write(work / "dataset_manifest.json", read(work / "dataset/manifest.json"))
    verification_log = work / "logs/tokenizer-verify.log"
    if not verification_log.exists():
        verification_log = work / "logs/tokenizer.log"
    verifications = [json.loads(line) for line in verification_log.read_text(encoding="utf-8").splitlines()
                     if line.startswith('{"status": ')]
    if not any(row.get("sampled_stream_verified") is True
               and row.get("identity_sha256") == tokenizer["identity_sha256"] for row in verifications):
        raise ValueError("The Tokenizer sampled stream has no matching successful replay")
    write(work / "tokenizer_isolation_report.json", {
        "status": "PASS", "stream_replayed": True, "identity_sha256": tokenizer["identity_sha256"],
        "sha256": tokenizer["tokenizer_snapshot_sha256"], "sampling_policy": tokenizer["sampling_policy"],
        "sampled": tokenizer["sampled"], "sampled_stream_sha256": tokenizer["sampled_text_stream_sha256"],
        "vocab_size": tokenizer["actual_vocab_size"],
    })
    write(work / "stage_exposure_report.json", {
        "base": stage_meta["base"][2]["training_data_identity"],
        "cpt": {key: stage_meta["cpt"][2][key] for key in ("local_data_exposure", "stage_training")},
        "cpt_dataset_projection": verify_cpt_projection(audit, stage_meta["cpt"][2]["stage_training"]["inputs"]),
        "sft": {key: stage_meta["sft"][2][key] for key in ("local_data_exposure", "sft_parent",
                                                         "sft_base_exposure_audit", "sft_data_audit")},
    })
    sft_directory, sft_step, _ = stage_meta["sft"]
    if not sft_evaluation_complete(sft_directory, sft_step):
        raise ValueError("SFT final validation and release must be committed")
    with (work / "training_metrics.jsonl").open("w", encoding="utf-8") as stream:
        updates = {stage: [] for stage in STAGES}
        finished = {}
        for row in event_traces(work, stage_meta):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if row["event"] == "update":
                updates[row["stage"]].append(row)
            else:
                finished[row["stage"]] = row
    previous, _, _, _ = load_checkpoint_with_tokenizer(stage_meta["base"][0], 50, "cpu")
    summary = {}
    for stage, (directory, step, saved) in stage_meta.items():
        weights, _, _, _ = load_checkpoint_with_tokenizer(directory, step, "cpu", load_optimizer=True)
        if weights.keys() != previous.keys():
            raise ValueError(f"{stage} changed architecture during the fixed-model acceptance run")
        # BASE stores some BF16 parameters that the native CPT checkpoint publishes in FP32.
        delta = max((current.double() - previous[name].double()).abs().max().item()
                    for name, current in weights.items() if current.numel())
        finite_weights = all(torch.isfinite(value).all().item() for value in weights.values())
        previous = weights
        rows = updates[stage]
        losses = [row["window_ce"] if stage == "sft" else row["loss_per_target"] for row in rows]
        peak_allocated = max((row.get("peak_allocated") or 0 for row in rows), default=0) or None
        peak_reserved = max((row.get("peak_reserved") or 0 for row in rows), default=0) or None
        peak_reserved_mib = None
        if stage == "sft":
            peak_allocated = finished[stage]["peak_memory_bytes"]
            log = (work / "logs/sft-bf16.log").read_text(encoding="utf-8")
            peak_reserved_mib = float(re.search(r"SFT CUDA peak.*reserved: ([\d.]+)MiB", log)[1])
        if peak_reserved is not None:
            peak_reserved_mib = peak_reserved / 2**20
        passed = ([row["step"] for row in rows] == list(range(1, step + 1))
                  and all(row["valid_targets"] > 0 and row["step_seconds"] > 0 for row in rows)
                  and all(map(math.isfinite, losses)) and finite_weights and math.isfinite(delta) and delta > 0.0)
        summary[stage] = {
            "status": "PASS" if passed else "FAIL", "updates": len(rows), "expected_updates": step,
            "checkpoint_id": saved["checkpoint_id"], "weights_max_abs_change": delta if math.isfinite(delta) else None,
            "supervised_targets": sum(row["valid_targets"] for row in rows),
            "update_seconds": sum(row["step_seconds"] for row in rows),
            "peak_allocated_bytes": peak_allocated, "peak_reserved_mib": peak_reserved_mib,
            "loss_range_nats": [min(losses), max(losses)] if losses else None,
            "attention": "sdpa", "compute_dtype": saved["model_config"]["compute_dtype"],
        }
    xml_path = work / "logs/regression.xml"
    if xml_path.exists():
        tests = test_counts(xml_path)
        gpu_report = work / "logs/gpu-regression.xml"
        if gpu_report.exists():
            tests["gpu"] = test_counts(gpu_report)
        write(work / "test_results.json", tests)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
        text=True,
    ).strip()
    memory = Path("/proc/meminfo").read_text().splitlines()
    packages = {}
    for name in ("flash-attn", "fla-core", "triton", "einops", "pyarrow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    environment = {"python": sys.version, "platform": platform.platform(),
                   "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                   "cuda_capability": torch.cuda.get_device_capability(),
                   "cuda_bf16": torch.cuda.is_bf16_supported(), "nvidia_smi": gpu, "packages": packages,
                   "linux_memory": memory[:3], "work_disk_free_bytes": shutil.disk_usage(work).free,
                   "lockfile_sha256": sha256_file(Path("uv.lock"))}
    telemetry = work / "gpu-device-samples.csv"
    if telemetry.exists():
        samples = [line.rsplit(",", 1)[-1].strip() for line in telemetry.read_text().splitlines()]
        memory_values = [int(value) for value in samples if value.isdecimal()]
        if memory_values:
            environment["device_memory_samples"] = {"peak_mib": max(memory_values), "count": len(memory_values),
                                                     "scope": "CPT and SFT validation run"}
    write(work / "environment.json", environment)
    sealed_test = work / "sealed_test.json"
    test = read(sealed_test) if sealed_test.exists() else {}
    frozen = work / "frozen_checkpoint.json"
    test_bound = bool(test.get("split_exhausted") and test.get("split") == "test" and frozen.exists()
                      and test["checkpoint_id"] == read(frozen)["checkpoint_id"])
    result = {"scope": "pinned ModelScope LCCC subset and single-GPU engineering smoke run",
              "split_isolation": audit["status"], "tokenizer": "PASS", "stages": summary, **statuses(work),
              "sealed_test": {"status": "PASS" if test_bound else "NOT_VERIFIED", **test}}
    fa2_source = work / "optional-gpu/flash_attn-2.8.3.tar.gz"
    if fa2_source.exists():
        result["fa2_source"] = {"path": str(fa2_source), "sha256": sha256_file(fa2_source)}
    write(work / "acceptance_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("resume", "cache", "freeze", "minhash", "collect"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args(argv)
    actions = {"resume": verify_resume, "cache": verify_cache, "freeze": freeze,
               "minhash": minhash_diagnostic, "collect": collect}
    actions[args.phase](args.work.resolve())


if __name__ == "__main__":
    main()
