"""Cross-entry-point regressions for local data and provenance."""

import json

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


def test_tokenizer_rejects_alias_to_flat_validation_shard(tmp_path):
    validation = tmp_path / "val.parquet"
    pq.write_table(pa.table({"text": ["reserved for validation"]}), validation)
    (tmp_path / "train.parquet").symlink_to(validation)
    with pytest.raises(ValueError, match="Tokenizer shard.*held-out"):
        sampling_inputs([tmp_path])


@pytest.mark.parametrize("split", ["val", "test"])
def test_tokenizer_rejects_hardlink_to_protected_shard(tmp_path, split):
    write_splits(tmp_path, **{split: [{"text": "reserved for evaluation"}]})
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "part.parquet").hardlink_to(tmp_path / split / "part.parquet")
    with pytest.raises(ValueError, match="Tokenizer shard.*held-out"):
        sampling_inputs([tmp_path])


def test_fingerprinting_only_cannot_claim_complete_scan(tmp_path):
    write_splits(tmp_path, train=[{"text": "content"}], val=[{"text": "content"}])
    report = audit_split_isolation(tmp_path, check_text=False)
    assert report["status"] == "NOT_VERIFIED"
    assert not report["complete"]


def test_casefold_is_explicit_for_case_sensitive_corpora(tmp_path):
    write_splits(tmp_path, train=[{"text": "Example Key A"}], val=[{"text": "example key a"}])
    assert audit_split_isolation(tmp_path)["passed"]
    audited = audit_split_isolation(tmp_path, casefold=True)
    assert audited["status"] == "FAIL" and audited["counts"]["casefold"] == 1


def test_fragment_containment_and_short_greetings_are_distinguished(tmp_path):
    from nanochat.lifecycle_isolation import scan_fragments

    excerpt = "仅供最终验证的上下文片段包含独特问题与完整作答以及对应引证"
    write_splits(tmp_path, train=[{"text": "亲爱的您好。前置章节。" + excerpt + "。后续章节。"}],
                 val=[{"text": "您好。今天有风。"}], test=[{"text": excerpt}])
    shards = audit_split_isolation(tmp_path)["shards"]
    matches = scan_fragments(shards)
    assert matches["candidate_pairs"] == 1
    assert matches["candidates"][0]["first"][0] == "test"
    assert matches == scan_fragments(list(reversed(shards)))
    assert matches["below_window"] == 1
    with pytest.raises(ValueError, match="limit"):
        scan_fragments(shards, max_docs=2)


def approved_corpus(tmp_path, *, name="sample", identities=True):
    from data.parquet.convert_to_parquet import convert_datasets
    from nanochat.lifecycle_isolation import audit_corpus

    source = tmp_path / "source"
    source.mkdir()
    for split, text in {
        "train": "Pretraining examples about restoring antique timepieces.",
        "val": "Review how honey bees locate flowers across a meadow.",
        "test": "Held-out geometric puzzles with entirely unique drawings.",
    }.items():
        (source / f"{split}.jsonl").write_text(json.dumps({"text": text, "origin": split}) + "\n", encoding="utf-8")
    config = {"datasets": [{"name": name, "path": "source",
                            **({"document_id_field": "origin", "group_field": "origin"} if identities else {}),
                            "split_files": {split: f"{split}.jsonl" for split in ("train", "val", "test")}}]}
    convert_datasets(config, tmp_path, tmp_path / "out")
    root, proof = tmp_path / "out" / name, tmp_path / "proof"
    assert audit_corpus(root, proof)["status"] == ("PASS" if identities else "INCOMPLETE")
    return root, proof


def test_strict_lifecycle_rejects_missing_lineage(tmp_path):
    from data.cli import main
    from data.parquet.quality import verify_manifest

    root, proof = approved_corpus(tmp_path, identities=False)
    assert "group_id: 0/3" in json.loads((proof / "split_isolation_report.json").read_bytes())["error"]
    with pytest.raises(ValueError, match="group_id: 0/3"):
        verify_manifest(root, reject_cross_split=True)
    assert main(["verify", "--dataset-dir", str(root), "--reject-cross-split"]) == 1
    assert verify_manifest(root, reject_cross_split=True, require_split_identities=False)["status"] == "ok"
    with pytest.raises(ValueError, match="group_id: 0/3"):
        verify_manifest(root, require_split_identities=True, identity_exemptions=("source_document_id",))
    evidence = verify_manifest(root, require_split_identities=True,
                               identity_exemptions=("group_id", "source_document_id"))["split_identities"]
    assert evidence == {"total_rows": 3, "represented_rows": {"group_id": 0, "source_document_id": 0},
                        "exemptions": ["group_id", "source_document_id"]}


def test_tokenizer_rejects_two_train_paths_to_the_same_shard(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    train.mkdir()
    val.mkdir()
    source = train / "source.parquet"
    pq.write_table(pa.table({"text": ["training text"]}), source)
    pq.write_table(pa.table({"text": ["validation text"]}), val / "part.parquet")
    hardlink = train / "hardlink.parquet"
    hardlink.hardlink_to(source)
    with pytest.raises(ValueError, match="aliases another Train shard"):
        sampling_inputs([tmp_path])
    assert "aliases another shard" in audit_split_isolation(tmp_path, check_text=False)["error"]
    hardlink.unlink()
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Dataset directory was supplied more than once"):
        sampling_inputs([tmp_path, alias], ["original", "alias"])


def test_tokenizer_detects_a_replaced_input_before_publication(tmp_path, monkeypatch, capsys):
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.tok_train import main

    data = tmp_path / "data"
    write_splits(data, train=[{"text": "source material for the small tokenizer"}],
                 val=[{"text": "reserved for validation"}])
    output = tmp_path / "tokenizer"
    fit = RustBPETokenizer.train_from_iterator

    def replace_after_fit(*args, **kwargs):
        trained = fit(*args, **kwargs)
        replacement = tmp_path / "replacement.parquet"
        pq.write_table(pa.table({"text": ["different corpus"]}), replacement)
        replacement.replace(data / "train" / "part.parquet")
        return trained

    monkeypatch.setattr(RustBPETokenizer, "train_from_iterator", staticmethod(replace_after_fit))
    monkeypatch.setenv("NANOCHAT_STRICT_DATA_ISOLATION", "1")
    with pytest.raises(SystemExit) as error:
        main(["--dataset-path", str(data), "--output-dir", str(output), "--vocab-size", "272"])
    assert error.value.code == 2
    assert "Strict tokenizer training requires --data-isolation-report" in capsys.readouterr().err
    monkeypatch.delenv("NANOCHAT_STRICT_DATA_ISOLATION")
    with pytest.raises(SystemExit) as error:
        main(["--dataset-path", str(data), "--output-dir", str(output), "--vocab-size", "272"])
    assert error.value.code == 2
    assert "Tokenizer source shard changed during sampling" in capsys.readouterr().err
    assert not output.exists()


def test_strict_lifecycle_blocks_an_old_report_without_coverage(tmp_path):
    from data.parquet.quality import verify_manifest
    from nanochat.lifecycle_isolation import bind_report

    root, proof = approved_corpus(tmp_path)
    with pytest.raises(ValueError, match="Identity exemption for group_id"):
        verify_manifest(root, reject_cross_split=True, identity_exemptions=("group_id",))
    path = proof / "split_isolation_report.json"
    report = json.loads(path.read_bytes())
    del report["split_identities"]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete split identity coverage"):
        bind_report(path, audit_split_isolation(root, check_text=False))


@pytest.mark.parametrize("artifact", ["shard", "manifest", "near-review"])
def test_report_binds_mutations_after_admission(tmp_path, artifact):
    from nanochat.lifecycle_isolation import bind_report

    root, proof = approved_corpus(tmp_path)
    report = proof / "split_isolation_report.json"
    inventory = audit_split_isolation(root, check_text=False)
    assert bind_report(report, inventory)["status"] == "PASS"
    if artifact == "shard":
        path = next((root / "train").glob("*.parquet"))
        pq.write_table(pa.table({"text": ["Changed after admission"]}), path)
    elif artifact == "manifest":
        with (root / "manifest.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
    else:
        (proof / "near_duplicate_review.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed|differs"):
        bind_report(report, audit_split_isolation(root, check_text=False))


def test_sealed_keys_block_model_selection_without_the_raw_test(tmp_path):
    from nanochat.lifecycle_isolation import bind_report
    from nanochat.training_routes.admission import prompt_key
    from nanochat.training_routes.data_exposure import base_records, check_sources, require_test_independence

    root, proof = approved_corpus(tmp_path)
    inventory = audit_split_isolation(root, check_text=False)
    records = base_records({"shards": inventory["shards"],
                            "lifecycle": {"dataset": bind_report(proof / "split_isolation_report.json", inventory)}})
    test_sources = [row for row in records if row["data_role"] == "SEALED_FINAL_TEST"]
    next((root / "test").glob("*.parquet")).unlink()
    held = set()
    check_sources(test_sources, held, train=False)
    with pytest.raises(ValueError, match="Reserved Test"):
        require_test_independence({("prompt", prompt_key("Held-out geometric puzzles with entirely unique drawings."))}, held)
    assert any(row["data_role"] == "TOKENIZER_TRAIN" for row in records)


def test_strict_ancestry_rechecks_independent_audit_dependencies(tmp_path):
    from nanochat.lifecycle_isolation import bind_report
    from nanochat.training_routes.data_exposure import checkpoint_history, require_strict_history

    root, proof = approved_corpus(tmp_path)
    inventory = audit_split_isolation(root, check_text=False)
    dataset = bind_report(proof / "split_isolation_report.json", inventory)
    saved = {"checkpoint_id": "qualified-base", "training_data_identity": {
        "shards": inventory["shards"], "isolation": {"complete": True},
        "lifecycle": {"dataset": dataset, "tokenizer": {"status": "PASS"}},
    }}
    history = checkpoint_history(saved)
    require_strict_history(history)
    with (proof / "fragment_report.json").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="dependency changed"):
        require_strict_history(history)


def test_formal_base_uses_the_same_admission_and_sealed_sources(tmp_path):
    from nanochat.training_ops.formal_recipe import _bind_isolation
    from scripts.training_cli import base_parser

    root, proof = approved_corpus(tmp_path, name="base")
    report = proof / "split_isolation_report.json"
    stage = {"mode": "base", "args": ["--dataset-path=data/base"]}
    spec = {"stages": [stage], "training_ops": {"data_quality": {"isolation_reports": {"base": str(report)}}},
            "formal_window": {"strict_data_isolation": True}}
    _bind_isolation(spec, root.parent)
    args = base_parser().parse_args(stage["args"])
    assert args.strict_data_isolation and args.data_isolation_report == str(report)
    assert args.dataset_path == [str(root)]
    sources = spec["formal_window"]["exposure_sources"]
    assert [row["representation"] for row in sources if row["data_role"] == "SEALED_FINAL_TEST"] == ["protected_keys"]
    assert all("/test/" not in row["path"] for row in sources)


def test_checkpoint_detects_a_changed_stage_exposure(tmp_path):
    from dataclasses import asdict
    from nanochat.checkpoint_manager import CheckpointError, load_checkpoint, save_checkpoint
    from nanochat.training_routes.data_exposure import PROTOCOL
    from test_checkpoint_manager import checkpoint_weights_fixture, make_tokenizer, small_config

    tokenizer = make_tokenizer()
    exposure = {"protocol": PROTOCOL, "strict": True, "complete": True, "sources": []}
    parent = {"checkpoint_dir": str(tmp_path / "parent"), "step": 100, "checkpoint_id": "a" * 32}
    save_checkpoint(tmp_path, 1, checkpoint_weights_fixture(tokenizer), None,
                    {"model_config": asdict(small_config(tokenizer)), "local_data_exposure": exposure,
                     "data_exposure_parent": parent}, tokenizer=tokenizer)
    load_checkpoint(tmp_path, 1, "cpu")
    path = tmp_path / "meta_000001.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["local_data_exposure"]["complete"] = False
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(CheckpointError, match="stage data exposure SHA-256 mismatch"):
        load_checkpoint(tmp_path, 1, "cpu")


@pytest.mark.parametrize("role", ["TOKENIZER_TRAIN", "TEACHER_TRAIN", "REPLAY_TRAIN"])
def test_upstream_training_roles_are_checked(role, tmp_path):
    from nanochat.dataset_isolation import checked_sha256
    from nanochat.training_routes.admission import prompt_key
    from nanochat.training_routes.data_exposure import check_sources, source_record

    row = tmp_path / "history.jsonl"
    row.write_text('{"text":"Same protected example"}\n', encoding="utf-8")
    source = source_record(row, checked_sha256(row)[0], role, "cpt")
    check_sources([source], {("prompt", prompt_key("Separate evaluation"))}, train=True)
    with pytest.raises(ValueError, match=f"Historical {role}.*Validation leakage"):
        check_sources([source], {("prompt", prompt_key("Same protected example"))}, train=True)


def test_unknown_checkpoint_cannot_enter_strict_history():
    from nanochat.training_routes.data_exposure import checkpoint_history, require_strict_history

    history = checkpoint_history({"checkpoint_id": "legacy"})
    with pytest.raises(ValueError, match="ancestry is unverified"):
        require_strict_history(history)
