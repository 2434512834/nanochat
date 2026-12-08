import shutil
from types import SimpleNamespace

from tasks.base.base_eval import bpb_input_contract, build_base_eval_report


def test_bpb_splits_bind_bytes_and_survive_dataset_relocation(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    (original / "shard_00000.parquet").write_bytes(b"training sample")
    (original / "shard_06542.parquet").write_bytes(b"validation sample")
    copied = tmp_path / "copied"
    shutil.copytree(original, copied)

    def fingerprints(root):
        paths = {
            "train": [root / "shard_00000.parquet"],
            "val": [root / "shard_06542.parquet"],
        }
        return bpb_input_contract(paths, root)[0]

    baseline = fingerprints(original)
    assert fingerprints(copied) == baseline
    (copied / "shard_06542.parquet").write_bytes(b"replaced validation sample")
    updated = fingerprints(copied)
    assert updated["val"] != baseline["val"]
    assert updated["train"] == baseline["train"]


def test_generalization_gap_and_data_are_in_the_report_contract():
    args = SimpleNamespace(max_per_task=-1, calibration_bins=10, device_batch_size=1,
                           split_tokens=128, seed=42, data_dir="/some/path")
    meta = {"resolved_checkpoint": {"source": "base", "model_tag": "pilot", "step": 4}}
    runtime = {"device_type": "cuda", "compute_dtype": "torch.bfloat16", "world_size": 1,
               "tokenizer_fingerprint": "sha256:" + "a" * 64}

    def report(val):
        return build_base_eval_report(
            args, meta, 128, {"bpb"}, None, {"train": 2.0, "val": 3.0}, [], [],
            device_type="cuda", bpb_runtime=runtime,
            bpb_data_fingerprints={"train": "sha256:" + "b" * 64, "val": "sha256:" + val * 64},
        )

    first = report("c")
    assert first["metrics"]["generalization_gap_bpb"] == 1.0
    assert first["inference_config"]["bpb"] == runtime
    assert first["suite_config"]["bpb"]["data_dir"] is None
    assert first["eval_suite_fingerprint"] != report("d")["eval_suite_fingerprint"]
