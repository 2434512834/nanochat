"""Packed Base documents must remain independent when the opt-in mode is used."""

import copy
import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from data.parquet.convert_to_parquet import convert_datasets
import nanochat.gpt as gpt_module
import nanochat.dataloader as dataloader
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.flash_attention import AttentionBackend, SDPA, flash_attn_func
from nanochat.gpt import GPT, GPTConfig


class TinyTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend] + [int(doc)] * (1 + int(doc) % 3) for doc in documents]


@pytest.fixture
def tiny_shard(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(
        pa.table({"text": [str(number) for number in range(1, 12)]}),
        train / "data.parquet", row_group_size=4,
    )
    return tmp_path


def packed_loader(data_dir, *, independent_documents, state=None, cache_bytes=0,
                  track_packed_refs=False,
                  device="cpu"):
    return tokenizing_distributed_data_loader_with_state_bos_bestfit(
        TinyTokenizer(), 1, 7, "train", device=device, data_dir=data_dir,
        tokenizer_batch_size=2, buffer_size=2, shuffle_seed=19,
        resume_state_dict=state, independent_documents=independent_documents,
        row_group_cache_bytes=cache_bytes,
        track_packed_refs=track_packed_refs,
    )


def test_packing_masks_only_cross_document_targets_and_replays(tiny_shard):
    x, y, state, document_ids = next(packed_loader(tiny_shard, independent_documents=True))
    x, y, document_ids = x.clone(), y.clone(), document_ids.clone()
    ids = document_ids[0].tolist()
    assert ids[0] == 0
    stop = ids.index(-1) if -1 in ids else len(ids)
    assert all(value == -1 for value in ids[stop:])
    boundaries = [i for i in range(1, stop) if ids[i] != ids[i - 1]]
    assert boundaries
    assert all(ids[i] == ids[i - 1] + 1 for i in boundaries)
    assert x[0, 0].item() == 0
    for i in range(1, stop):
        if i in boundaries:
            assert x[0, i].item() == 0
            assert y[0, i - 1].item() == -1
        else:
            assert y[0, i - 1].item() == x[0, i].item()
    assert all(y[0, i].item() != -1 for i in range(stop - 1) if i + 1 not in boundaries)
    if stop < len(ids):
        assert torch.all(y[0, stop - 1:] == -1)
    # BOS occurs only at a document start in this tokenizer. Even the last
    # target (whose input position is outside document_ids) may not predict it.
    assert not torch.any(y == 0)

    resumed = next(packed_loader(tiny_shard, independent_documents=True, state=state))
    assert torch.equal(resumed[0], x)
    assert torch.equal(resumed[1], y)
    assert torch.equal(resumed[3], document_ids)

    with pytest.raises(ValueError, match="independent_documents"):
        next(packed_loader(tiny_shard, independent_documents=False, state=state))

    traced = next(packed_loader(tiny_shard, independent_documents=True,
                                track_packed_refs=True))[2]
    packed_refs = traced["packed_refs"]
    metrics = traced["batch_metrics"]
    assert len(traced["read_refs"]) == metrics["documents_read"]
    assert len(packed_refs) == metrics["documents_packed"]
    assert (sum(item["input_tokens"] for item in packed_refs) + metrics["padding_tokens"]
            == metrics["input_tokens"])
    assert sum(item["supervised_tokens"] for item in packed_refs) == metrics["supervised_tokens"]
    assert sum(item["cropped_tokens"] for item in packed_refs) == metrics["cropped_tokens"]
    assert all(len(item["ref"]) == 4 and item["file"].endswith("data.parquet")
               for item in packed_refs)
    assert "packed_refs" not in state


def test_obfd_window_is_default_eligible_and_exactly_resumable(tmp_path):
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": ["1", "2", "3"]}), val / "data.parquet")

    def batch(policy, state=None):
        return next(tokenizing_distributed_data_loader_with_state_bos_bestfit(
            TinyTokenizer(), 1, 7, "val", device="cpu", data_dir=tmp_path,
            tokenizer_batch_size=3, buffer_size=3, independent_documents=True,
            packing_policy=policy, resume_state_dict=state,
        ))

    x, y, state, docs = batch("obfd")
    assert state["version"] == 3
    assert state["config"]["packing_algorithm"] == "obfd_window_v1"
    assert x[0, :4].tolist() == [0, 2, 2, 2]
    rx, ry, _, rd = batch("obfd", state)
    assert torch.equal(x, rx) and torch.equal(y, ry) and torch.equal(docs, rd)
    legacy = batch("fifo_bestfit")[2]
    assert legacy["version"] == 2
    assert legacy["config"]["packing_algorithm"] == "fifo_bestfit_v1"
    with pytest.raises(ValueError, match="packing algorithm"):
        batch("obfd", legacy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_packed_batches_match_cpu_with_reused_buffers(tiny_shard, monkeypatch):
    pinned_allocations = []
    original_empty = torch.empty

    def record_empty(*args, **kwargs):
        result = original_empty(*args, **kwargs)
        if kwargs.get("pin_memory"):
            pinned_allocations.append(result.is_pinned())
        return result

    monkeypatch.setattr(dataloader.torch, "empty", record_empty)
    cpu_loader = packed_loader(tiny_shard, independent_documents=True,
                               track_packed_refs=True)
    cuda_loader = packed_loader(tiny_shard, independent_documents=True,
                                track_packed_refs=True,
                                device=torch.device("cuda", 0))

    for _ in range(12):
        cpu_x, cpu_y, cpu_state, cpu_ids = next(cpu_loader)
        gpu_x, gpu_y, gpu_state, gpu_ids = next(cuda_loader)
        assert gpu_x.device.type == gpu_y.device.type == gpu_ids.device.type == "cuda"
        assert torch.equal(gpu_x.cpu(), cpu_x)
        assert torch.equal(gpu_y.cpu(), cpu_y)
        assert torch.equal(gpu_ids.cpu(), cpu_ids)
        assert gpu_state["packed_refs"] == cpu_state["packed_refs"]
        assert gpu_state["batch_metrics"] == cpu_state["batch_metrics"]
    assert len(pinned_allocations) >= 2
    assert all(pinned_allocations)


def test_packing_mode_required_in_v2_resume(tiny_shard):
    x, y, state = next(packed_loader(tiny_shard, independent_documents=False))
    x, y = x.clone(), y.clone()
    old_state = copy.deepcopy(state)
    del old_state["config"]["independent_documents"]
    resumed_x, resumed_y, _ = next(packed_loader(tiny_shard, independent_documents=False, state=state))
    assert torch.equal(resumed_x, x)
    assert torch.equal(resumed_y, y)
    for mode in (False, True):
        with pytest.raises(ValueError, match="independent_documents"):
            next(packed_loader(tiny_shard, independent_documents=mode, state=old_state))
    for algorithm in (None, "cropping_bestfit_v1"):
        old_state = copy.deepcopy(state)
        if algorithm is None:
            del old_state["config"]["packing_algorithm"]
        else:
            old_state["config"]["packing_algorithm"] = algorithm
        with pytest.raises(ValueError, match="Unsupported dataloader packing"):
            next(packed_loader(tiny_shard, independent_documents=False, state=old_state))

    val = tokenizing_distributed_data_loader_bos_bestfit(
        TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tiny_shard,
        tokenizer_batch_size=2, buffer_size=2, independent_documents=True,
    )
    val_batch = next(val)
    assert len(val_batch) == 3
    assert val_batch[2].shape == val_batch[0].shape


def test_manifest_bytes_and_cleaning_policy_bind_loader_resume(tiny_shard, caplog):
    shard = tiny_shard / "train" / "data.parquet"
    relative = "train/data.parquet"
    manifest_path = tiny_shard / "manifest.json"
    manifest = {
        "schema_version": 2,
        "normalization_version": "nfc-newlines-v1",
        "cleaning_fingerprint": "rule-set-a",
        "splits": {"train": {"shards": [relative]}},
        "shard_integrity": {relative: {
            "size_bytes": shard.stat().st_size,
            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        }},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _, _, state = next(packed_loader(tiny_shard, independent_documents=False))
    assert state["config"]["dataset_manifests"][0]["cleaning_fingerprint"] == "rule-set-a"
    assert "legacy_full_shard_sha256" not in state["config"]

    manifest["cleaning_fingerprint"] = "rule-set-b"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_signature"):
        next(packed_loader(tiny_shard, independent_documents=False, state=state))

    manifest["cleaning_fingerprint"] = "rule-set-a"
    manifest["shard_integrity"][relative]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        next(packed_loader(tiny_shard, independent_documents=False))

    manifest["shard_integrity"][relative]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest["quality_report"] = {"exact_duplicates": {"cross_split": 2}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    next(packed_loader(tiny_shard, independent_documents=False))
    assert "2 exact duplicates across splits" in caplog.text
    for loader in (tokenizing_distributed_data_loader_with_state_bos_bestfit,
                   tokenizing_distributed_data_loader_bos_bestfit):
        with pytest.raises(ValueError, match="exact duplicates across splits"):
            next(loader(
                TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tiny_shard,
                tokenizer_batch_size=2, buffer_size=2, reject_cross_split_duplicates=True,
            ))


def test_strict_loader_detects_duplicates_between_dataset_directories(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for directory, train, val in ((first, "shared", "one"), (second, "two", "shared")):
        for split, text in (("train", train), ("val", val)):
            folder = directory / split
            folder.mkdir(parents=True)
            pq.write_table(pa.table({"text": [text]}), folder / "data.parquet")
    with pytest.raises(ValueError, match="Combined dataset has an exact duplicate"):
        next(tokenizing_distributed_data_loader_bos_bestfit(
            TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=[first, second],
            tokenizer_batch_size=1, buffer_size=1, reject_cross_split_duplicates=True,
        ))


def test_legacy_full_shard_hash_detects_same_size_same_mtime_change(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    shard = train / "data.parquet"
    pq.write_table(pa.table({"text": ["1", "2", "3", "4"]}), shard,
                   row_group_size=2, compression="NONE")
    _, _, state = next(packed_loader(tmp_path, independent_documents=False))
    assert state["config"]["legacy_full_shard_sha256"] is True
    metadata_signature = dataloader._dataset_signature([str(shard)])
    original_stat = shard.stat()

    pq.write_table(pa.table({"text": ["9", "2", "3", "4"]}), shard,
                   row_group_size=2, compression="NONE")
    os.utime(shard, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert shard.stat().st_size == original_stat.st_size
    assert shard.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert dataloader._dataset_signature([str(shard)]) == metadata_signature
    with pytest.raises(ValueError, match="dataset_signature"):
        next(packed_loader(tmp_path, independent_documents=False, state=state))

    old_state = copy.deepcopy(state)
    old_state["config"].pop("legacy_full_shard_sha256")
    old_state["config"]["dataset_signature"] = metadata_signature
    with pytest.raises(ValueError, match="dataset_signature"):
        next(packed_loader(tmp_path, independent_documents=False, state=old_state))


def test_text_cache_default_and_conflicts(tiny_shard):
    _, _, state = next(packed_loader(tiny_shard, independent_documents=False))
    assert "row_group_cache_stats" not in state
    assert "row_group_cache_bytes" not in state["config"]
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="row_group_cache_bytes"):
            next(packed_loader(tiny_shard, independent_documents=False, cache_bytes=invalid))


def test_sequential_cache_retains_batches_and_evicts(tiny_shard):
    def batches(capacity):
        return list(tokenizing_distributed_data_loader_with_state_bos_bestfit(
            TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tiny_shard,
            tokenizer_batch_size=2, buffer_size=2, finite=True, row_group_cache_bytes=capacity,
        ))

    plain, cached = batches(0), batches(400)
    assert len(plain) == len(cached) > 0
    assert cached[-1][2]["row_group_cache_stats"]["evictions"] > 0
    for left, right in zip(plain, cached):
        assert torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])


def test_row_group_cache_is_bounded_optional_and_preserves_batches(tiny_shard):
    plain = packed_loader(tiny_shard, independent_documents=False)
    cached = packed_loader(tiny_shard, independent_documents=False, cache_bytes=1_000_000)
    tiny_cache = packed_loader(tiny_shard, independent_documents=False, cache_bytes=1)
    final_state = final_tiny_state = None
    for _ in range(30):
        px, py, _ = next(plain)
        cx, cy, final_state = next(cached)
        tx, ty, final_tiny_state = next(tiny_cache)
        assert torch.equal(px, cx) and torch.equal(py, cy)
        assert torch.equal(px, tx) and torch.equal(py, ty)

    stats = final_state["row_group_cache_stats"]
    assert stats["hits"] > 0 and stats["misses"] > 0
    assert 0 < stats["bytes"] <= stats["capacity_bytes"]
    tiny_stats = final_tiny_state["row_group_cache_stats"]
    assert tiny_stats["hits"] == 0 and tiny_stats["oversized"] > 0
    assert tiny_stats["bytes"] <= tiny_stats["capacity_bytes"]
    with pytest.raises(ValueError, match="row_group_cache_bytes"):
        next(packed_loader(tiny_shard, independent_documents=False,
                           state=final_state, cache_bytes=0))


def test_row_group_cache_first_pass_has_no_hit_and_rejects_changed_file(tiny_shard):
    loader = packed_loader(tiny_shard, independent_documents=False, cache_bytes=1_000_000)
    _, _, state = next(loader)
    assert state["row_group_cache_stats"]["hits"] == 0
    shard = tiny_shard / "train" / "data.parquet"
    with shard.open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="changed during cached reading"):
        for _ in range(40):
            next(loader)


class FailingTokenizer(TinyTokenizer):
    def encode(self, documents, *, prepend, num_threads):
        if "bad" in documents:
            raise RuntimeError("synthetic tokenizer failure")
        return super().encode(documents, prepend=prepend, num_threads=num_threads)


def test_bad_rows_are_located_skipped_and_resume_stats_replay(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(
        pa.table({"text": ["1", None, "bad", "long", "2", "3"]}),
        train / "bad.parquet", row_group_size=6,
    )

    def loader(policy, state=None):
        return tokenizing_distributed_data_loader_with_state_bos_bestfit(
            FailingTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
            tokenizer_batch_size=6, buffer_size=2, shuffle_seed=19,
            bad_sample_policy=policy, max_document_chars=3,
            resume_state_dict=state,
        )

    with pytest.raises(ValueError, match=r"bad.parquet row_group=0 row=\d+.*(invalid_text_type|overlong_characters|empty_text)"):
        next(loader("error"))
    first = next(loader("skip"))
    stats = first[2]["bad_sample_stats_after"]
    assert {"invalid_text_type", "tokenizer_exception", "overlong_characters"} <= set(stats["by_reason"])
    assert {record["row"] for record in stats["recent"]} >= {1, 2, 3}
    assert all(record["file"].endswith("bad.parquet") for record in stats["recent"])

    resumed = next(loader("skip", state=first[2]))
    assert torch.equal(resumed[0], first[0]) and torch.equal(resumed[1], first[1])
    assert resumed[2]["bad_sample_stats_after"] == stats
    with pytest.raises(ValueError, match="bad_sample_policy"):
        next(loader("error", state=first[2]))


def test_whitespace_only_legacy_rows_cannot_become_bos_targets(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["", " \t"]}), train / "empty.parquet")
    with pytest.raises(ValueError, match="empty_text"):
        next(tokenizing_distributed_data_loader_bos_bestfit(
            TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
            tokenizer_batch_size=2, buffer_size=2, bad_sample_policy="error",
        ))


def test_all_rejected_rows_end_after_one_read_epoch(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": [None, None]}), train / "all_bad.parquet")
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
        tokenizer_batch_size=2, buffer_size=1, bad_sample_policy="skip",
    )
    with pytest.raises(ValueError, match="no valid documents in complete read epoch"):
        next(loader)


def test_bos_only_documents_yield_zero_targets_for_global_window_decision(tmp_path):
    class BosOnlyTokenizer:
        def get_bos_token_id(self):
            return 0

        def encode(self, documents, *, prepend, num_threads):
            return [[prepend] for _ in documents]

    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["first", "second"]}), train / "bos_only.parquet")
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        BosOnlyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
        tokenizer_batch_size=2, buffer_size=2, independent_documents=True,
    )
    x, y, state, document_ids = next(loader)
    assert torch.all(x == 0) and torch.all(y == -1)
    assert state["batch_metrics"]["supervised_tokens"] == 0
    assert document_ids.shape == x.shape


def test_distributed_all_rejected_rank_yields_zero_gradient_batch(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": [None, None]}),
                   train / "all_bad.parquet", row_group_size=1)
    for rank in (0, 1):
        monkeypatch.setattr(dataloader, "get_dist_info",
                            lambda rank=rank: (True, rank, rank, 2))
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
            tokenizer_batch_size=1, buffer_size=1, bad_sample_policy="skip",
            independent_documents=True,
        )
        x, y, state, document_ids = next(loader)
        assert x.shape == y.shape == document_ids.shape == (1, 7)
        assert torch.all(y == -1)
        assert state["batch_metrics"]["dummy_no_valid_data"]
        assert state["batch_metrics"]["padding_tokens"] == 7


def test_distributed_empty_val_rank_yields_global_sync_batch(tmp_path, monkeypatch):
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": ["1", "2"]}), val / "data.parquet")
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        TinyTokenizer(), 1, 7, "val", device="cpu", data_dir=tmp_path,
        tokenizer_batch_size=2, buffer_size=1, independent_documents=True,
    )
    x, y, document_ids = next(loader)
    assert x.shape == y.shape == document_ids.shape == (1, 7)
    assert torch.all(y == -1)


def test_bad_row_group_can_be_isolated_when_policy_skips(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(
        pa.table({"text": [str(i) for i in range(1, 9)]}),
        train / "groups.parquet", row_group_size=4,
    )
    original_get = pq.ParquetFile.read_row_group

    def fail_one_group(self, rg_idx, **kwargs):
        if rg_idx == 0:
            raise OSError("synthetic damaged row group")
        return original_get(self, rg_idx, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", fail_one_group)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
        tokenizer_batch_size=2, buffer_size=2, bad_sample_policy="skip",
        track_packed_refs=True,
    )
    state = None
    for _ in range(10):
        _, _, state = next(loader)
        if state["bad_sample_stats_after"]["by_reason"].get("row_group_read_error"):
            break
    assert state["bad_sample_stats_after"]["by_reason"]["row_group_read_error"] >= 4
    assert len(state["read_refs"]) == state["batch_metrics"]["documents_read"]
    assert any(record["row"] is None and record["row_group"] == 0
               for record in state["bad_sample_stats_after"]["recent"])


def test_online_shuffle_packing_resume_and_provenance(tmp_path):
    class ByteTokenizer:
        def to_snapshot_bytes(self):
            return b"boundary-byte-tokenizer-v1"

        def get_bos_token_id(self):
            return 256

        def get_vocab_size(self):
            return 257

        def get_encoding_versions(self):
            return {"test": "1"}

        def encode(self, texts, *, prepend, num_threads=8):
            return [[prepend, *text.encode("utf-8")] for text in texts]

    source = tmp_path / "source"
    source.mkdir()
    for split, texts in (("train", ["first", "你好", "third", "fourth", "fifth"]),
                         ("val", ["validation"]), ("test", ["test"])):
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts),
            encoding="utf-8",
        )
    config = {
        "rows_per_shard": 3, "row_group_size": 2,
        "datasets": [{"name": "sample", "path": "source", "split_files": {
            split: f"{split}.jsonl" for split in ("train", "val", "test")
        }}],
    }
    convert_datasets(config, tmp_path, tmp_path / "converted")
    dataset = tmp_path / "converted" / "sample"
    tokenizer = ByteTokenizer()

    def loader(*, state=None):
        return tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, 1, 7, "train", device="cpu", data_dir=dataset,
            tokenizer_batch_size=2, buffer_size=2, shuffle_seed=19,
            independent_documents=True, track_packed_refs=True,
            resume_state_dict=state,
        )

    online = loader()
    saved = None
    for index in range(10):
        ox, oy, online_state, od = next(online)
        assert all({"sample_id", "source_id", "domain"} <= set(item)
                   for item in online_state["packed_refs"])
        if index == 4:
            saved = online_state
            saved_x, saved_y, saved_ids = ox.clone(), oy.clone(), od.clone()
    assert "legacy_full_shard_sha256" not in saved["config"]
    rx, ry, _, rd = next(loader(state=saved))
    assert torch.equal(rx, saved_x) and torch.equal(ry, saved_y)
    assert torch.equal(rd, saved_ids)
    saved["config"]["token_cache_fingerprint"] = "legacy"
    with pytest.raises(ValueError, match="token_cache_fingerprint"):
        next(loader(state=saved))


@pytest.mark.parametrize("window", [(-1, 0), (2, 0)])
def test_segmented_sdpa_matches_separate_attention_for_full_and_sliding(window):
    torch.manual_seed(72)
    q = torch.randn(1, 7, 4, 8, requires_grad=True)
    k = torch.randn(1, 7, 2, 8, requires_grad=True)
    v = torch.randn(1, 7, 2, 8, requires_grad=True)
    ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
    # A selected fused backend must not bypass the document mask.
    unused_fused = AttentionBackend("fa3", object())
    actual = flash_attn_func(
        q, k, v, causal=True, window_size=window,
        backend=unused_fused, document_ids=ids,
    )
    expected = torch.cat([
        flash_attn_func(q[:, start:end], k[:, start:end], v[:, start:end],
                        causal=True, window_size=window, backend=SDPA)
        for start, end in ((0, 3), (3, 7))
    ], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    grad_a = torch.autograd.grad(actual[:, 3:].sum(), (q, k, v), retain_graph=True)
    for grad in grad_a:
        assert torch.count_nonzero(grad[:, :3]) == 0
    reused_ids = ids.clone()
    reused_ids[0, -1] = 0
    reused_output = flash_attn_func(
        q, k, v, causal=True, window_size=window, backend=SDPA,
        document_ids=reused_ids,
    )
    isolated_last = flash_attn_func(
        q[:, -1:], k[:, -1:], v[:, -1:],
        causal=True, window_size=window, backend=SDPA,
    )
    torch.testing.assert_close(reused_output[:, -1:], isolated_last, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="causal"):
        flash_attn_func(q, k, v, causal=False, backend=SDPA, document_ids=ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_segmented_gpu_gqa_keeps_fused_backend_selection_from_leaking():
    torch.manual_seed(93)
    q = torch.randn(1, 12, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 12, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 12, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0] * 5 + [1] * 7], device="cuda", dtype=torch.int32)
    actual = flash_attn_func(q, k, v, causal=True, window_size=(3, 0),
                             backend=AttentionBackend("fa3", object()), document_ids=ids)
    expected = torch.cat([
        flash_attn_func(q[:, start:end], k[:, start:end], v[:, start:end],
                        causal=True, window_size=(3, 0), backend=SDPA)
        for start, end in ((0, 5), (5, 12))
    ], dim=1)
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
    grad_v = torch.autograd.grad(actual[:, 5:].float().sum(), v)[0]
    assert torch.count_nonzero(grad_v[:, :5]) == 0


def test_gpt_reuses_one_document_attention_mask_for_each_window(monkeypatch):
    import nanochat.flash_attention as attention_module

    model = GPT(GPTConfig(sequence_len=12, vocab_size=32, n_layer=4, n_head=4,
                          n_kv_head=2, n_embd=32, window_pattern="SSSL",
                          short_window=3, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    original = attention_module._document_attention_mask
    created = []

    def count_masks(positions, same_document, left):
        created.append(left)
        return original(positions, same_document, left)

    monkeypatch.setattr(attention_module, "_document_attention_mask", count_masks)
    tokens = torch.arange(12).unsqueeze(0)
    documents = torch.tensor([[0] * 7 + [1] * 5], dtype=torch.int32)
    model(tokens, document_ids=documents)
    assert created == [3, 12]


@pytest.mark.parametrize("sliding", [False, True])
def test_gpt_b_logits_loss_and_gradients_ignore_changed_a(monkeypatch, sliding):
    monkeypatch.setattr(gpt_module, "COMPUTE_DTYPE", torch.float32)
    torch.manual_seed(23)
    config = GPTConfig(
        sequence_len=8, vocab_size=32, n_layer=2, n_head=4,
        n_kv_head=2, n_embd=32, window_pattern="SL",
    )
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    if sliding:
        model.window_sizes[0] = (2, 0)
    with torch.no_grad():
        model.smear_lambda.fill_(0.8)
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
        torch.nn.init.normal_(model.lm_head.weight, std=0.1)

    first = torch.tensor([[0, 3, 4, 5, 0, 6, 7, 8]])
    changed_a = torch.tensor([[0, 12, 13, 14, 0, 6, 7, 8]])
    ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
    targets = torch.tensor([[-1, -1, -1, -1, 6, 7, 8, 9]])

    def run(inputs):
        model.zero_grad(set_to_none=True)
        logits = model(inputs, document_ids=ids)[:, 4:].detach().clone()
        loss = model(inputs, targets, document_ids=ids)
        loss.backward()
        grads = {name: param.grad.detach().clone() for name, param in model.named_parameters()
                 if param.grad is not None}
        return logits, loss.detach().clone(), grads

    logits_1, loss_1, grads_1 = run(first)
    logits_2, loss_2, grads_2 = run(changed_a)
    torch.testing.assert_close(logits_1, logits_2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss_1, loss_2, atol=1e-6, rtol=1e-6)
    assert grads_1.keys() == grads_2.keys()
    for name in grads_1:
        torch.testing.assert_close(grads_1[name], grads_2[name], atol=1e-6, rtol=1e-6)

    # Changing a legal past token still affects the same document's final logits.
    changed_past = first.clone()
    changed_past[:, 5] = 11
    assert not torch.allclose(model(changed_past, document_ids=ids)[:, -1:], logits_1[:, -1:])

    # The future is invisible, even within the same document.
    changed_future = first.clone()
    changed_future[:, -1] = 11
    torch.testing.assert_close(model(changed_future, document_ids=ids)[:, 4:-1], logits_1[:, :-1],
                               atol=1e-6, rtol=1e-6)

    # Packed document boundaries do not change the phases sent to attention.
    observed = []
    hook = model.transformer.h[0].attn.register_forward_pre_hook(
        lambda _, args: observed.append(args[1]))
    try:
        model(first, document_ids=ids)
    finally:
        hook.remove()
    torch.testing.assert_close(observed[0], (model.cos[:, :8], model.sin[:, :8]), rtol=0, atol=0)

    # A uniform position shift preserves within-document relative phases in FP32.
    shifted = torch.tensor([[0, 3, 4, 0, 6, 7, 8, 0]])
    shifted_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2]], dtype=torch.int32)
    shifted_targets = torch.tensor([[-1, -1, -1, 6, 7, 8, 9, -1]])
    model.zero_grad(set_to_none=True)
    shifted_logits = model(shifted, document_ids=shifted_ids)[:, 3:7]
    shifted_loss = model(shifted, shifted_targets, document_ids=shifted_ids)
    shifted_loss.backward()
    torch.testing.assert_close(shifted_logits, logits_1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(shifted_loss, loss_1, atol=1e-6, rtol=1e-6)
    for name, param in model.named_parameters():
        if name in grads_1:
            torch.testing.assert_close(param.grad, grads_1[name], atol=1e-6, rtol=1e-6)

    # This setup has real cross-token mixing; the invariant would fail without
    # boundary handling, so a degenerate zero projection cannot pass this test.
    legacy_1 = model(first)[:, 4:]
    legacy_2 = model(changed_a)[:, 4:]
    assert not torch.allclose(legacy_1, legacy_2, atol=1e-6, rtol=1e-6)



@pytest.mark.parametrize("other", ["train", "test"])
def test_single_unmanifested_split_leak(tmp_path, other):
    texts = {"train": "训练", "val": "早安\n你好", other: "早安\r\n你好"}
    for split, text in texts.items():
        directory = tmp_path / split
        directory.mkdir()
        pq.write_table(pa.table({"text": [text]}), directory / "data.parquet")
    with pytest.raises(ValueError, match="exact duplicate across splits"):
        next(tokenizing_distributed_data_loader_bos_bestfit(
            TinyTokenizer(), 1, 7, "train", device="cpu", data_dir=tmp_path,
            tokenizer_batch_size=1, buffer_size=1, reject_cross_split_duplicates=True))
