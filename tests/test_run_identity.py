import json
import tarfile

import pytest

from nanochat.run_identity import RunRecorder, fingerprint_manifested_parquet, source_fingerprint


@pytest.mark.parametrize("change", ["edit", "add", "remove"])
def test_snapshot_rechecks_after_read(tmp_path, monkeypatch, change):
    from nanochat import run_identity as identity

    package = tmp_path / "nanochat"
    package.mkdir()
    src = package / "模块.py"
    src.write_bytes(b"v1")
    entries = source_fingerprint(tmp_path)["files"]
    target = tmp_path / "source.tar.gz"
    target.write_bytes(b"previous")
    write = identity._write_source_tar

    def race(*args):
        write(*args)
        if change == "remove":
            src.unlink()
        else:
            (src if change == "edit" else package / "extra.py").write_bytes(b"v2")

    monkeypatch.setattr(identity, "_write_source_tar", race)
    with pytest.raises(ValueError, match="source changed"):
        identity._source_snapshot(tmp_path, target, entries)
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".snapshot-*"))


def test_concurrent_snapshot_writers(tmp_path):
    from concurrent.futures import ProcessPoolExecutor
    from hashlib import sha256
    from multiprocessing import get_context
    from nanochat.run_identity import _source_snapshot

    (tmp_path / "nanochat").mkdir()
    (tmp_path / "nanochat/model.py").write_bytes(b"dirty worktree")
    entries = source_fingerprint(tmp_path)["files"]
    target = tmp_path / "shared.tar.gz"
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_source_snapshot, tmp_path, target, entries) for _ in range(4)]
        for job in jobs:
            job.result(timeout=60)
    with tarfile.open(target) as archive:
        assert archive.getnames() == ["nanochat/model.py"]
        member = archive.extractfile("nanochat/model.py")
        assert member is not None
        assert sha256(member.read()).hexdigest() == entries[0]["sha256"]
    assert not list(tmp_path.glob(".snapshot-*"))


def test_source_snapshot_is_recoverable_and_excludes_data_and_secrets(tmp_path):
    root = tmp_path / "source"
    (root / "nanochat").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "runs").mkdir()
    arithmetic = root / "experiments" / "arithmetic"
    arithmetic.mkdir(parents=True)
    (arithmetic / "profiles.json").write_text("{}")
    (arithmetic / "demo.py").write_text("steps = 10")
    (arithmetic / "results.json").write_text("private")
    (root / "nanochat" / "model.py").write_text("answer = 42\n", encoding="utf-8")
    (root / "data" / "train.parquet").write_bytes(b"private training bytes")
    (root / "data" / "secret.py").write_text("PASSWORD='private'\n", encoding="utf-8")
    (root / "runs" / "private.sh").write_text("export KEY=private\n", encoding="utf-8")
    (root / "uv.lock").write_text("https://user:password@example.com/private\n", encoding="utf-8")
    (root / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='toy'\n", encoding="utf-8")

    original = source_fingerprint(root)
    with RunRecorder(tmp_path / "output", "base", source_root=root,
                     effective_config={"device_type": "cpu", "max_seq_len": 32,
                                       "password": "should not appear"}) as recorder:
        recorder.log("update", step=1, valid_targets=12)
        manifest = json.loads((recorder.directory / "manifest.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in
                  (recorder.directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        with tarfile.open(recorder.directory / "source.tar.gz") as snapshot:
            names = snapshot.getnames()
            assert names == ["experiments/arithmetic/demo.py", "experiments/arithmetic/profiles.json",
                             "nanochat/model.py", "pyproject.toml"]
            member = snapshot.extractfile("nanochat/model.py")
            assert member is not None
            assert member.read() == b"answer = 42\n"

    assert manifest["source_fingerprint"] == original["sha256"]
    assert manifest["effective_config"] == {"device_type": "cpu", "max_seq_len": 32}
    assert [row["event"] for row in events] == ["started", "update"]
    assert events[1]["step"] == 1 and events[1]["valid_targets"] == 12
    assert events[0]["run_id"] == events[1]["run_id"] == recorder.run_id
    (root / "nanochat" / "model.py").write_text("answer = 43\n", encoding="utf-8")
    assert source_fingerprint(root)["sha256"] != original["sha256"]


def test_resume_keeps_run_id_and_creates_new_attempt(tmp_path):
    root = tmp_path / "source"
    (root / "nanochat").mkdir(parents=True)
    (root / "nanochat" / "model.py").write_text("x = 1\n", encoding="utf-8")
    first = RunRecorder(tmp_path / "output", "sft", source_root=root)
    first.close()
    second = RunRecorder(tmp_path / "output", "sft", source_root=root, run_id=first.run_id)
    second.close()
    assert second.run_id == first.run_id
    assert second.attempt_id != first.attempt_id
    with pytest.raises(ValueError, match="run_id"):
        RunRecorder(tmp_path / "output", "sft", source_root=root, run_id="../escape")


def test_task_fingerprint_preserves_manifest_shard_order(tmp_path):
    (tmp_path / "a.parquet").write_bytes(b"first")
    (tmp_path / "b.parquet").write_bytes(b"second")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cache_version": 1, "repo_id": "toy/dataset",
                                    "subset": "main", "split": "train",
                                    "files": ["a.parquet", "b.parquet"]}), encoding="utf-8")
    original = fingerprint_manifested_parquet(manifest)
    manifest.write_text(json.dumps({"cache_version": 1, "repo_id": "toy/dataset",
                                    "subset": "main", "split": "train",
                                    "files": ["b.parquet", "a.parquet"]}), encoding="utf-8")
    assert fingerprint_manifested_parquet(manifest) != original
    manifest.write_text(json.dumps({"cache_version": 1, "repo_id": "toy/dataset",
                                    "subset": "main", "split": "train",
                                    "files": ["a.parquet", "b.parquet"]}), encoding="utf-8")
    (tmp_path / "b.parquet").write_bytes(b"changed")
    assert fingerprint_manifested_parquet(manifest) != original
