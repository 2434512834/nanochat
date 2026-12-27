import errno
import hashlib
import io
import json
import os
import sys
import zipfile
from contextlib import nullcontext
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat import common
from nanochat.disk_preflight import check_free_space
from nanochat.offline import configure_offline_environment, offline_enabled
from nanochat import offline
from eval.base_eval import ensure_core_bundle
from tasks.common import load_hub_dataset
from nanochat.tokenizer import RustBPETokenizer
from nanochat import flash_attention


@pytest.fixture(autouse=True)
def isolate_offline_settings(monkeypatch):
    # configure_offline_environment writes directly to os.environ, including
    # during the FA3 cache test. Restore every setting before the next test.
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                "WANDB_MODE", "HF_HUB_DISABLE_PROGRESS_BARS"):
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:
            monkeypatch.setenv(key, "")
            monkeypatch.delenv(key)


@pytest.mark.parametrize("complete_part", [False, True])
def test_hf_range_retries_from_committed_offset_or_reuses_complete_part(tmp_path, monkeypatch, complete_part):
    from scripts import qwen4_download_official_ranges as download

    body = b"0123456789"
    row = {"name": "fixture.safetensors", "bytes": len(body),
           "declared_sha256": hashlib.sha256(body).hexdigest()}
    parts = tmp_path / "range_parts"
    parts.mkdir()
    part = parts / "fixture.safetensors.part"
    part.write_bytes(body if complete_part else body[:2])
    final = tmp_path / row["name"]
    monkeypatch.setattr(download, "DESTINATION", tmp_path)
    monkeypatch.setattr(download, "PARTS", parts)
    retries = []
    monkeypatch.setattr(download.time, "sleep", retries.append)
    offsets = []

    class Response(io.BytesIO):
        status = 206

        def __init__(self, offset, fail):
            super().__init__(body[offset:])
            self.headers = {"Content-Range": f"bytes {offset}-{len(body) - 1}/{len(body)}"}
            self.fail = fail

        def read(self, size=-1):
            if self.fail and self.tell():
                raise TimeoutError("simulated download interruption")
            return super().read(3 if self.fail else size)

    def open_range(request, *, timeout):
        offset = int(request.get_header("Range").removeprefix("bytes=").removesuffix("-"))
        assert not final.exists()
        assert part.read_bytes() == body[:offset]
        offsets.append(offset)
        return Response(offset, fail=len(offsets) == 1)

    monkeypatch.setattr(download.urllib.request, "urlopen", open_range)
    result = download.download_shard(row, max_attempts=2)

    assert offsets == ([] if complete_part else [2, 5])
    assert retries == ([] if complete_part else [5])
    assert result["sha256"] == row["declared_sha256"]
    assert final.read_bytes() == body and not part.exists()
    assert download.download_shard(row, max_attempts=1)["reused"]


@pytest.mark.parametrize("initial,expected", [(None, "offline"), ("online", "offline"),
                                              ("offline", "offline"), ("disabled", "disabled")])
def test_offline_switch_configures_library_network_guards(monkeypatch, initial, expected):
    if initial is None:
        monkeypatch.delenv("WANDB_MODE", raising=False)
    else:
        monkeypatch.setenv("WANDB_MODE", initial)
    assert not offline_enabled({"NANOCHAT_OFFLINE": "0"})
    assert offline_enabled({"NANOCHAT_OFFLINE": "TRUE"})
    with pytest.raises(ValueError, match="NANOCHAT_OFFLINE"):
        offline_enabled({"NANOCHAT_OFFLINE": "tru"})
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert configure_offline_environment()
    assert common.os.environ["HF_HUB_OFFLINE"] == "1"
    assert common.os.environ["WANDB_MODE"] == expected


def test_offline_download_uses_cache_and_fails_before_network(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setattr(common.urllib.request, "urlopen", lambda _: pytest.fail("network was called"))
    cache = tmp_path / "cached.zip"
    cache.write_bytes(b"complete cached bytes")
    assert common.download_file_with_lock("https://example.test/file", "cached.zip") == str(cache)
    with pytest.raises(FileNotFoundError, match="NANOCHAT_OFFLINE=1"):
        common.download_file_with_lock("https://example.test/file", "missing.zip")


def test_download_publishes_complete_file_and_discards_failed_stage(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("NANOCHAT_OFFLINE", raising=False)

    def good_response(_):
        stream = io.BytesIO(b"complete")
        stream.headers = {"Content-Length": "8"}
        return stream

    monkeypatch.setattr(common.urllib.request, "urlopen", good_response)
    assert common.download_file_with_lock("https://example.test/file", "good.bin")
    assert (tmp_path / "good.bin").read_bytes() == b"complete"

    class FailingResponse(io.BytesIO):
        headers = {"Content-Length": "100"}

        def read(self, _size=-1):
            raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(common.urllib.request, "urlopen", lambda _: FailingResponse(b"partial"))
    with pytest.raises(OSError) as error:
        common.download_file_with_lock("https://example.test/file", "failed.bin")
    assert error.value.errno == errno.ENOSPC
    assert not (tmp_path / "failed.bin").exists()
    assert not list(tmp_path.glob(".failed.bin.*.tmp"))


def test_offline_task_cache_checks_identity_and_missing_shards(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    dataset = tmp_path / "task_data" / "org--toy" / "default" / "train"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        load_hub_dataset("org/toy")
    dataset.mkdir(parents=True)
    shard = dataset / "00000.parquet"
    pq.write_table(pa.table({"answer": ["yes"]}), shard)
    (dataset / "manifest.json").write_text(json.dumps([shard.name]), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_hub_dataset("org/toy")
    assert "identity mismatch" in offline._task_cache_issues(tmp_path, "org/toy", "default", "train")[0]
    manifest = {"cache_version": 1, "repo_id": "org/toy", "subset": "default",
                "split": "train", "files": [shard.name]}
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert load_hub_dataset("org/toy")[0] == {"answer": "yes"}
    shard.unlink()
    with pytest.raises(FileNotFoundError, match="00000.parquet"):
        load_hub_dataset("org/toy")
    (dataset / "manifest.json").write_text(json.dumps({**manifest, "repo_id": "other/toy"}), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_hub_dataset("org/toy")


@pytest.mark.parametrize(("extra", "message"), [
    ('"files":["unlisted.parquet"],', "Duplicate JSON key"),
    ('"nonfinite":NaN,', "JSON numbers must be finite"),
])
def test_task_cache_rejects_ambiguous_json_in_all_entry_points(monkeypatch, tmp_path, extra, message):
    from nanochat.run_identity import fingerprint_manifested_parquet

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    dataset = tmp_path / "task_data" / "org--toy" / "default" / "train"
    dataset.mkdir(parents=True)
    pq.write_table(pa.table({"answer": ["yes"]}), dataset / "00000.parquet")
    manifest = dataset / "manifest.json"
    manifest.write_text('{' + extra + '"cache_version":1,"repo_id":"org/toy",'
                        '"subset":"default","split":"train","files":["00000.parquet"]}',
                        encoding="utf-8")

    assert message in "\n".join(offline._task_cache_issues(tmp_path, "org/toy", "default", "train"))
    with pytest.raises(ValueError, match=message):
        load_hub_dataset("org/toy")
    with pytest.raises(ValueError, match=message):
        fingerprint_manifested_parquet(manifest)


def test_online_task_download_commits_manifest_after_shards(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("NANOCHAT_OFFLINE", raising=False)
    sink = io.BytesIO()
    pq.write_table(pa.table({"answer": ["yes"]}), sink)

    def response(url):
        payload = b'["https://example.test/shard"]' if url.startswith("https://huggingface.co/api/") else sink.getvalue()
        stream = io.BytesIO(payload)
        stream.headers = {"Content-Length": str(len(payload))}
        return stream

    monkeypatch.setattr("tasks.common.urllib.request.urlopen", response)
    assert load_hub_dataset("org/toy")[0] == {"answer": "yes"}
    directory = tmp_path / "task_data" / "org--toy" / "default" / "train"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cache_version"] == 1 and manifest["files"] == ["00000.parquet"]
    assert manifest["integrity"]["00000.parquet"]["size"] == len(sink.getvalue())
    assert len(manifest["integrity"]["00000.parquet"]["sha256"]) == 64
    assert not list(directory.glob(".*.tmp"))

    # A valid Parquet replacement must not silently change training/evaluation data.
    pq.write_table(pa.table({"answer": ["no"]}), directory / "00000.parquet")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_hub_dataset("org/toy")
    assert "SHA256 mismatch" in offline._task_cache_issues(
        tmp_path, "org/toy", "default", "train")[0]


def test_cached_eval_archive_extracts_without_network(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setattr(common.urllib.request, "urlopen", lambda _: pytest.fail("network was called"))
    archive = tmp_path / "eval_bundle.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("eval_bundle/core.yaml", "icl_tasks: []\n")
        stream.writestr("eval_bundle/eval_meta_data.csv", "Eval Task,Random baseline\n")
        stream.writestr("eval_bundle/eval_data/task.jsonl", "{}\n")
    directory = ensure_core_bundle()
    assert (tmp_path / "eval_bundle" / "core.yaml").is_file()
    assert directory == str(tmp_path / "eval_bundle")


def test_tiktoken_cache_miss_is_blocked_offline(monkeypatch):
    import tiktoken.load as tiktoken_load

    original = tiktoken_load.read_file
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")

    def fake_get_encoding(_name):
        return tiktoken_load.read_file("https://example.test/uncached.tiktoken")

    monkeypatch.setattr("nanochat.tokenizer.tiktoken.get_encoding", fake_get_encoding)
    with pytest.raises(FileNotFoundError, match="NANOCHAT_OFFLINE=1"):
        RustBPETokenizer.from_pretrained("uncached")
    assert tiktoken_load.read_file is original


@pytest.mark.parametrize("flag", ["NANOCHAT_OFFLINE", "HF_HUB_OFFLINE"])
def test_offline_fa3_reads_cache_without_hub_probe(monkeypatch, flag):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("NANOCHAT_OFFLINE", raising=False)
    monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(flash_attention.torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(flash_attention.torch.cuda, "get_device_capability", lambda _device: (8, 9))
    expected = object()

    def fail_probe(_repo, **kwargs):
        pytest.fail("has_kernel would contact the Hub")

    def cached(repo, *, version):
        assert (repo, version) == ("kernels-community/flash-attn3", 1)
        return SimpleNamespace(flash_attn_interface=expected)

    fake_kernels = SimpleNamespace(
        install_kernel=lambda repo, *, version: None,
        get_kernel=cached,
        has_kernel=fail_probe,
    )
    monkeypatch.setitem(sys.modules, "kernels", fake_kernels)
    flash_attention._load_flash_attention_3.cache_clear()
    try:
        assert flash_attention._load_flash_attention_3("cuda:0") is expected
    finally:
        flash_attention._load_flash_attention_3.cache_clear()


@pytest.mark.parametrize("modern,capability,expected", [
    (True, (8, 0), {"version": 1}),
    (False, (8, 0), {"revision": "main"}),
    (True, (9, 0), {"revision": "main"}),
])
def test_fa3_load_and_preflight_select_same_release(monkeypatch, modern, capability, expected):
    for flag in ("NANOCHAT_OFFLINE", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(flash_attention.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(flash_attention.torch.cuda, "get_device_capability", lambda device: capability)
    calls = []
    repo = offline.fa3_repository(capability)

    def current(name, *, version=None, revision=None, local_files_only=False):
        assert local_files_only
        calls.append((name, {"version": version} if version else {"revision": revision}))

    def legacy(name, revision, local_files_only=False):
        current(name, revision=revision, local_files_only=local_files_only)

    def get(name, **selector):
        calls.append((name, selector))
        return SimpleNamespace(flash_attn_interface="loaded")

    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(
        install_kernel=current if modern else legacy, get_kernel=get,
        has_kernel=lambda name, **selector: calls.append((name, selector)) or True))
    flash_attention._load_flash_attention_3.cache_clear()
    try:
        assert offline._fa3_cache_issue(repo) is None
        assert flash_attention._load_flash_attention_3("cuda") == "loaded"
        assert calls == [(repo, expected)] * (2 if capability[0] == 9 else 3)
    finally:
        flash_attention._load_flash_attention_3.cache_clear()


def test_disk_preflight_uses_output_mount_and_reports_estimate(monkeypatch, tmp_path):
    checked = []

    def disk_usage(path):
        checked.append(path)
        return SimpleNamespace(free=100)

    monkeypatch.setattr("nanochat.disk_preflight.shutil.disk_usage", disk_usage)
    target = tmp_path / "new" / "nested" / "out.pt"
    assert check_free_space(target, 90, reserve_bytes=0)["free_bytes"] == 100
    assert checked == [tmp_path]
    with pytest.raises(OSError) as error:
        check_free_space(target, 90, reserve_bytes=11, label="checkpoint")
    assert error.value.errno == errno.ENOSPC
    assert "checkpoint" in str(error.value)


def test_preflight_offline_aggregates_independent_missing_resources(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setattr(offline, "_fa3_cache_issue", lambda _repo: "FA3 kernel: missing cache")
    issues = offline.preflight_offline(
        dataset_paths=[tmp_path / "missing-data"],
        tokenizer_dir=tmp_path / "tokenizer", need_token_bytes=True,
        model_paths=[tmp_path / "model.pt"],
        task_caches=[("org/toy", "default", "train")], core_eval=True,
        attention_backend="fa3", device_capability=(9, 0), base_dir=tmp_path,
    )
    assert len(issues) == 7
    assert all(any(label in issue for issue in issues) for label in
               ("dataset", "tokenizer", "model checkpoint", "task", "CORE evaluation", "FA3 kernel"))
    assert sum("tokenizer" in issue for issue in issues) == 2


def test_preflight_offline_accepts_complete_local_resources(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setattr(offline, "_fa3_cache_issue", lambda _repo: None)
    dataset = tmp_path / "dataset"
    for split in ("train", "val"):
        directory = dataset / split
        directory.mkdir(parents=True)
        pq.write_table(pa.table({"text": ["hello"]}), directory / "one.parquet")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_bytes(b"tokenizer")
    (tokenizer / "token_bytes.pt").write_bytes(b"bytes")
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    task = tmp_path / "task_data" / "org--toy" / "default" / "train"
    task.mkdir(parents=True)
    (task / "00000.parquet").write_bytes(b"shard")
    (task / "manifest.json").write_text(json.dumps({
        "cache_version": 1, "repo_id": "org/toy", "subset": "default", "split": "train",
        "files": ["00000.parquet"],
    }), encoding="utf-8")
    archive = tmp_path / "eval_bundle.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("eval_bundle/core.yaml", "icl_tasks: []\n")
        stream.writestr("eval_bundle/eval_meta_data.csv", "Eval Task,Random baseline\n")
        stream.writestr("eval_bundle/eval_data/task.jsonl", "{}\n")
    assert offline.preflight_offline(
        dataset_paths=[dataset], tokenizer_dir=tokenizer, need_token_bytes=True,
        model_paths=[model], task_caches=[("org/toy", "default", "train")],
        core_eval=True, attention_backend="fa3", device_capability=(8, 9), base_dir=tmp_path,
    ) == []


def test_preflight_offline_keeps_online_loading_lazy(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "0")
    monkeypatch.setattr(offline, "_fa3_cache_issue", lambda _repo: pytest.fail("cache was probed"))
    assert offline.preflight_offline(dataset_paths=[tmp_path / "missing"],
                                    core_eval=True, attention_backend="fa3", base_dir=tmp_path) == []


def test_fa3_preflight_only_inspects_local_cache(monkeypatch):
    calls = []

    def install_kernel(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        raise FileNotFoundError("not cached")

    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(install_kernel=install_kernel))
    assert "no compatible local cache" in offline._fa3_cache_issue("org/kernel")
    assert calls == [("org/kernel", {"revision": "main", "local_files_only": True})]
