import json
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer
from scripts.tok_benchmark import benchmark


def test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite(tmp_path):
    data = tmp_path / "data"
    for split in ("train", "val"):
        (data / split).mkdir(parents=True)
    repeated = "中文数字 12345678 English text; " * 20
    pq.write_table(pa.table({"text": [repeated] * 2 + [repeated[::-1]] * 2,
                             "source_id": ["alpha", "alpha", "beta", "beta"],
                             "domain": ["general"] * 4}), data / "train" / "part.parquet", row_group_size=2)
    pq.write_table(pa.table({"text": ["validation only"]}), data / "val" / "part.parquet")
    quotas = tmp_path / "quotas.json"
    quotas.write_text(json.dumps({"alpha": 0.5, "beta": 0.5}), encoding="utf-8")
    output = tmp_path / "tokenizer-v1"
    command = [sys.executable, "-m", "scripts.tok_train", "--dataset-path", str(data),
               "--output-dir", str(output), "--max-chars", "1000", "--doc-cap", "300",
               "--vocab-size", "512", "--seed", "7", "--quota-field", "source_id",
               "--quotas-json", str(quotas)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sampled"]["characters"] == 1000
    assert manifest["sampled"]["by_quota"] == {"alpha": 500, "beta": 500}
    report = benchmark(RustBPETokenizer.from_directory(output),
                       [("chinese", "中文训练之外的句子。"), ("digits", "2026-12-13 123456")],
                       threads=[1, 2], batch_sizes=[1, 2], repeats=2)
    assert report["tokenizer_snapshot_sha256"] == manifest["tokenizer_snapshot_sha256"]
    assert report["compression"]["chinese"]["tokens_per_character"] > 0
    assert len(report["encoding_rates"]) == 4
    reused = subprocess.run(command, capture_output=True, text=True)
    assert reused.returncode == 0, reused.stderr
    assert '"status": "reused"' in reused.stdout
    with (data / "train" / "part.parquet").open("ab") as stream:
        stream.write(b"changed source bytes")
    mismatch = subprocess.run(command, capture_output=True, text=True)
    assert mismatch.returncode != 0
    assert "different source or settings" in mismatch.stderr
