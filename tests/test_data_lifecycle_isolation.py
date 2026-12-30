"""Cross-entry-point regressions for local data and provenance."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.dataset_isolation import audit_split_isolation
from nanochat.training_routes.admission import SplitGuard
from scripts.tok_train import sampling_inputs


def write_splits(root, **splits):
    for split, rows in splits.items():
        path = root / split / "part.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.mark.parametrize("field", ["family_id", "session_id", "parent_id"])
def test_base_checks_declared_lifecycle_lineage(tmp_path, field):
    other = "sample_id" if field == "parent_id" else field
    write_splits(tmp_path, train=[{"text": "unrelated training content", field: "linked"}],
                 val=[{"text": "different development content", other: "linked"}])
    report = audit_split_isolation(tmp_path)
    assert not report["passed"]
    assert "identity crosses splits" in report["error"]


def test_source_local_document_ids_share_rules_with_native_stage(tmp_path):
    train = {"text": "unrelated training document", "dataset_id": "one", "source_document_id": 7}
    val = {"text": "different validation document", "dataset_id": "two", "source_document_id": "7"}
    write_splits(tmp_path, train=[train], val=[val])
    assert audit_split_isolation(tmp_path)["passed"]
    guard = SplitGuard("cpt", include_documents=True, session_isolation=True)
    guard.check(val, True)
    guard.check(train, False)
    with pytest.raises(ValueError, match="document"):
        guard.check(dict(train, dataset_id="two"), False)


def test_tokenizer_rejects_alias_to_protected_partition(tmp_path):
    write_splits(tmp_path, val=[{"text": "only allowed for validation"}])
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "sample.parquet").symlink_to(tmp_path / "val" / "part.parquet")
    with pytest.raises(ValueError, match="Tokenizer shard.*Train"):
        sampling_inputs([tmp_path])


def test_fingerprinting_only_cannot_claim_complete_scan(tmp_path):
    write_splits(tmp_path, train=[{"text": "content"}], val=[{"text": "content"}])
    report = audit_split_isolation(tmp_path, check_text=False)
    assert report["status"] == "NOT_VERIFIED"
    assert not report["complete"]
