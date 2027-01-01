import json
import os
import random
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from datetime import timedelta
from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat import dataloader
from nanochat.tokenized_cache import TokenizedCache
from nanochat.tokenizer import tokenizer_sha256
from nanochat.training_routes.mtp import future_labels


class SyntheticTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend] + [token] * (1 + token % 8) for token in map(int, documents)]


@pytest.fixture
def training_shards(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    for name, documents in (("first", range(1, 16)), ("second", range(16, 26))):
        table = pa.table({"text": [str(document) for document in documents]})
        pq.write_table(table, train / f"{name}.parquet", row_group_size=5)
    return tmp_path


def read_batches(loader, count):
    # Retain each checkpoint after the generator advances, but copy the reused token buffers.
    return [(x.tolist(), y.tolist(), state) for x, y, state in islice(loader, count)]


class BodyBOSTokenizer(SyntheticTokenizer):
    def __init__(self):
        self.encoded = []

    def to_snapshot_bytes(self):
        return b"body-bos-test"

    def encode(self, documents, *, prepend, num_threads):
        self.encoded.extend(documents)
        return [[prepend, 60, prepend, 61] if text == "bad"
                else [prepend, int(text), int(text) + 1, int(text) + 2] for text in documents]


def body_bos_batches(root, tokenizer, *, cache=None, policy="skip", resume=None):
    return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, 8, "val", device="cpu", data_dir=root,
        buffer_size=2, tokenizer_batch_size=1, independent_documents=True,
        tokenized_cache_dir=cache, bad_sample_policy=policy, resume_state_dict=resume,
    )


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("policy", ["error", "skip"])
def test_tokenizer_bos_in_document_body_is_rejected(tmp_path, cached, policy):
    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": ["2", "bad", "8", "14", "20"]}), split / "data.parquet")
    cache = tmp_path / "cache" if cached else None
    tokenizer = BodyBOSTokenizer()

    def run(tokenizer, resume=None):
        with closing(body_bos_batches(tmp_path, tokenizer, cache=cache, policy=policy, resume=resume)) as loader:
            return [(x.clone(), y.clone(), state, docs.clone()) for x, y, state, docs in loader]

    if policy == "error":
        with pytest.raises(ValueError, match="invalid_token_sequence .*BOS inside the document body"):
            run(tokenizer)
        assert tokenizer.encoded == ["2", "bad"]
        return

    batches = run(tokenizer)
    assert [y.tolist() for _, y, _, _ in batches] == [
        [[2, 3, 4, -1, 8, 9, 10, -1]],
        [[14, 15, 16, -1, 20, 21, 22, -1]],
    ]
    x, y, _, docs = batches[0]
    assert x.tolist() == [[0, 2, 3, 4, 0, 8, 9, 10]]
    assert docs.tolist() == [[0, 0, 0, 0, 1, 1, 1, 1]]
    horizons = future_labels(y, 3, 0, transitions=docs[:, 1:] != docs[:, :-1])
    assert [labels.tolist() for labels in horizons] == [
        [[3, 4, -1, -1, 9, 10, -1]],
        [[4, -1, -1, -1, 10, -1]],
        [[-1, -1, -1, -1, -1]],
    ]
    assert [state["batch_metrics"]["rejected_rows_during_batch"] for _, _, state, _ in batches] == [1, 0]
    for _, _, state, _ in batches:
        stats = state["bad_sample_stats_after"]
        assert stats["rejected_rows"] == 1
        assert stats["by_reason"] == {"invalid_token_sequence": 1}
        assert [record["row"] for record in stats["recent"]] == [1]

    for start, (_, _, state, _) in enumerate(batches):
        resumed = run(BodyBOSTokenizer(), json.loads(json.dumps(state)))
        assert len(resumed) == len(batches) - start
        for actual, expected in zip(resumed, batches[start:], strict=True):
            for index in (0, 1, 3):
                torch.testing.assert_close(actual[index], expected[index])
            assert actual[2] == expected[2]


def test_body_bos_legacy_and_damaged_cache(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": ["bad", "8"]}), split / "data.parquet")
    cache_dir = tmp_path / "cache"

    def run(tokenizer, cache):
        with closing(body_bos_batches(tmp_path, tokenizer, cache=cache)) as loader:
            return [(x.tolist(), y.tolist(), state, docs.tolist()) for x, y, state, docs in loader]

    reference = run(BodyBOSTokenizer(), None)
    tokenizer = BodyBOSTokenizer()
    with ExitStack() as resources:
        legacy = TokenizedCache(
            resources, cache_dir, dataset=reference[0][2]["config"]["dataset_signature"],
            tokenizer=tokenizer_sha256(tokenizer),
            preprocessing={"bos": 0, "max_document_chars": None, "max_document_tokens": None},
        )
        legacy.encode(["bad"], [None], lambda texts, refs: [[0, 60, 0, 61]])
    legacy_file, = cache_dir.glob("*.sqlite3")

    assert run(tokenizer, cache_dir) == reference
    assert tokenizer.encoded == ["bad", "8"]
    current_file, = set(cache_dir.glob("*.sqlite3")) - {legacy_file}

    warm = BodyBOSTokenizer()
    assert run(warm, cache_dir) == reference
    assert warm.encoded == ["bad"]
    with closing(sqlite3.connect(current_file)) as connection, connection:
        connection.execute("UPDATE documents SET payload = ?", (b"[0,60,0,61]",))
    recovered = BodyBOSTokenizer()
    assert run(recovered, cache_dir) == reference
    assert recovered.encoded == ["bad", "8"]


def _body_bos_distributed_worker(rank, root, rendezvous):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))

    def run(resume=None, steps=8):
        trace = []
        with closing(dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            BodyBOSTokenizer(), 1, 4, "train", device="cpu", data_dir=root,
            buffer_size=1, tokenizer_batch_size=1, shuffle_seed=1, bad_sample_policy="skip",
            resume_state_dict=resume,
        )) as loader:
            for _ in range(steps):
                x, y, state = next(loader)
                counts = torch.zeros(2, dtype=torch.long)
                counts[rank] = y.ne(-1).sum()
                dist.all_reduce(counts)
                trace.append((x.tolist(), y.tolist(), state, counts.tolist()))
        return trace

    try:
        baseline = run()
        assert any(counts in ([0, 3], [3, 0]) for _, _, _, counts in baseline)
        assert any(state["bad_sample_stats_after"]["rejected_rows"] for _, _, state, _ in baseline)
        checkpoint = json.loads(json.dumps(baseline[2][2]))
        assert run(checkpoint, steps=6) == baseline[2:]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_body_bos_skip_replays_across_two_ranks(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["bad", "8"]}), train / "data.parquet", row_group_size=1)
    torch.multiprocessing.spawn(
        _body_bos_distributed_worker,
        args=(str(tmp_path), (tmp_path / "gloo").as_uri()),
        nprocs=2,
    )


def test_persistent_tokenized_cache_is_equivalent_and_versioned(tmp_path):
    class CountingTokenizer(SyntheticTokenizer):
        def __init__(self, version):
            self.version = version
            self.calls = 0

        def to_snapshot_bytes(self):
            return self.version

        def encode(self, documents, *, prepend, num_threads):
            self.calls += 1
            return super().encode(documents, prepend=prepend, num_threads=num_threads)

    split = tmp_path / "val"
    split.mkdir()
    shard = split / "data.parquet"
    pq.write_table(pa.table({"text": ["1", "2", "3"]}), shard)
    cache = tmp_path / "cache"

    def run(tokenizer, directory, resume=None, max_document_tokens=None):
        with closing(dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, 1, 3, "val", device="cpu", data_dir=tmp_path,
            buffer_size=2, tokenizer_batch_size=2, independent_documents=True,
            resume_state_dict=resume, tokenized_cache_dir=directory, max_document_tokens=max_document_tokens,
        )) as batches:
            return [(x.tolist(), y.tolist(), state, docs.tolist()) for x, y, state, docs in batches]

    before = run(CountingTokenizer(b"v1"), None)
    cold = CountingTokenizer(b"v1")
    assert run(cold, cache) == before
    assert cold.calls > 0
    warm = CountingTokenizer(b"v1")
    assert run(warm, cache) == before
    assert run(warm, cache, before[1][2]) == before[1:]
    assert warm.calls == 0
    cache_file, = cache.glob("*.sqlite3")
    with closing(sqlite3.connect(cache_file)) as connection, connection:
        connection.execute("UPDATE documents SET payload = ?", (b"corrupt",))
    recovered = CountingTokenizer(b"v1")
    assert run(recovered, cache) == before
    assert recovered.calls > 0
    concurrent_cache = tmp_path / "concurrent_cache"
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(run, CountingTokenizer(b"v1"), concurrent_cache) for _ in range(2)]
        assert all(job.result() == before for job in jobs)
    other = CountingTokenizer(b"v2")
    assert run(other, cache) == before
    assert other.calls > 0
    changed_config = CountingTokenizer(b"v1")
    run(changed_config, cache, max_document_tokens=20)
    assert changed_config.calls > 0
    pq.write_table(pa.table({"text": ["1", "2", "4"]}), shard)
    changed_data = CountingTokenizer(b"v1")
    assert run(changed_data, cache) != before
    assert changed_data.calls > 0
    assert len(list(cache.glob("*.sqlite3"))) == 4


def test_experiment_pack_preserves_fixed_input_and_target_order():
    from nanochat.corpus.fixed_batches import pack

    tokenizer = SyntheticTokenizer()
    texts = ["1", "2", "5", "7"]
    legacy = [token for doc in tokenizer.encode(texts, prepend=0, num_threads=1) for token in doc]
    rows = torch.tensor(legacy[:12]).view(2, 1, 6)
    x, y = pack(tokenizer, texts, 2, 1, 5)
    assert torch.equal(x, rows[..., :-1])
    assert torch.equal(y, rows[..., 1:].masked_fill(rows[..., 1:] == 0, -1))


@pytest.mark.parametrize("length", [128 << 10, 256 << 10, 512 << 10, 1 << 20])
def test_long_context_data_load_and_resume(tmp_path, length):
    class RunLengthTokenizer(SyntheticTokenizer):
        def encode(self, documents, *, prepend, num_threads):
            return [[prepend] + [7] * int(document) for document in documents]

    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": [str(length + 3)]}), split / "long.parquet")

    def loader(state=None):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            RunLengthTokenizer(), 1, length, "val", device="cpu", data_dir=tmp_path,
            buffer_size=1, tokenizer_batch_size=1, independent_documents=True,
            resume_state_dict=state,
        )

    with closing(loader()) as batches:
        x, y, _, boundaries = next(batches)
        assert x.shape == y.shape == boundaries.shape == (1, length)
        assert x[0, 0] == 0 and torch.all(y == 7) and torch.all(boundaries == 0)
        x, y, state, boundaries = next(batches)
        expected = x.clone(), y.clone(), boundaries.clone()
        assert torch.all(y[0, :3] == 7) and torch.all(y[0, 3:] == -1)
        assert next(batches, None) is None
    with closing(loader(state)) as resumed:
        x, y, _, boundaries = next(resumed)
        assert all(torch.equal(actual, want) for actual, want in zip((x, y, boundaries), expected))
        assert next(resumed, None) is None


@pytest.mark.parametrize("separate", [False, True])
def test_reused_rows_clear_padding_after_full_batch(tmp_path, separate):
    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": ["3", "3", "1"]}), split / "short.parquet")
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        SyntheticTokenizer(), 2, 4, "val", device="cpu", data_dir=tmp_path,
        buffer_size=1, tokenizer_batch_size=1, independent_documents=separate)
    assert next(loader)[1].tolist() == [[3] * 4, [3] * 4]
    x, y, state, *extra = next(loader)
    assert x.tolist() == [[0, 1, 1, 0], [0] * 4]
    assert y.tolist() == [[1, 1, -1, -1], [-1] * 4]
    if separate:
        assert extra[0].tolist() == [[0, 0, 0, -1], [-1] * 4]
    metrics = state["batch_metrics"]
    assert metrics["padding_tokens"] == 5
    assert metrics["synthetic_targets_masked"] == 6
    assert metrics["supervised_tokens"] == 2
    assert next(loader, None) is None


def test_lossless_validation_replays_tail_and_counts_every_document_once(tmp_path):
    class SequenceTokenizer(SyntheticTokenizer):
        def encode(self, documents, *, prepend, num_threads):
            return [[prepend, *map(int, document.split())] for document in documents]

    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": ["1 2 3", "4 5 6 7 8 9", "10"]}),
                   split / "tiny.parquet")

    def loader(state=None):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            SequenceTokenizer(), 1, 4, "val", device="cpu", data_dir=tmp_path,
            buffer_size=2, tokenizer_batch_size=2, resume_state_dict=state,
            track_packed_refs=True,
        )

    result = read_batches(loader(), 20)
    assert len(result) == 3
    assert [token for _, y, _ in result for token in y[0] if token > 0] == list(range(1, 11))
    assert all(state["batch_metrics"]["cropped_tokens"] == 0 for _, _, state in result)
    assert sum(state["batch_metrics"]["documents_started"] for _, _, state in result) == 3
    assert result[0][2]["batch_metrics"]["documents_packed"] == 1
    assert result[2][2]["buffer_offsets"][0] == 5
    checkpoint = json.loads(json.dumps(result[2][2]))
    assert [batch[:2] for batch in read_batches(loader(checkpoint), 20)] == [result[-1][:2]]


@pytest.mark.skipif(os.name == "nt", reason="Windows ctime does not track inode changes")
def test_parquet_byte_verification_reuses_unchanged_identity(tmp_path, monkeypatch):
    path = tmp_path / "test.parquet"
    path.write_bytes(b"first")
    # Fresh files are deliberately rehashed until their change time clears the
    # filesystem timestamp tick. Use an expired stat identity for the cache case.
    time.sleep((dataloader._PARQUET_STAT_SETTLE_NS + 50_000_000) / 1_000_000_000)
    calls = []
    original = dataloader._sha256_file

    def trace(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(dataloader, "_sha256_file", trace)
    first = dataloader.verified_parquet_sha256(path)
    assert dataloader.verified_parquet_sha256(path) == first
    assert len(calls) == 1
    stamp = path.stat()
    path.write_bytes(b"other")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    second = dataloader.verified_parquet_sha256(path)
    assert second != first
    assert len(calls) == 2

    # Model the overlay filesystem reporting identical stat data for two
    # writes in one tick. Both are recent and must be read from disk.
    fresh_identity = dataloader._shard_stat(path)
    monkeypatch.setattr(dataloader, "_shard_stat", lambda path: fresh_identity)
    monkeypatch.setattr(dataloader, "_PARQUET_STAT_SETTLE_NS", 60_000_000_000)
    assert dataloader.verified_parquet_sha256(path) == second
    path.write_bytes(b"third")
    assert dataloader.verified_parquet_sha256(path) != second
    assert len(calls) == 4


def make_loader(data_dir, state=None, *, shuffle_seed=42, **kwargs):
    return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        SyntheticTokenizer(), 2, 6, "train", tokenizer_batch_size=2,
        device="cpu", resume_state_dict=state, buffer_size=4, data_dir=data_dir,
        shuffle_seed=shuffle_seed, **kwargs,
    )


def read_document_epochs(data_dir, monkeypatch, rank, world_size, *, seed=42, epochs=2, **kwargs):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (world_size > 1, rank, rank, world_size))
    batches = dataloader._document_batches(
        "train", None, 2, data_dir=data_dir, shuffle_seed=seed, **kwargs,
    )
    reads = defaultdict(list)
    while True:
        documents, info = next(batches)
        if info["epoch"] > epochs:
            break
        assert len(documents) == len(info["refs"])
        reads[info["epoch"]].extend(
            (document, tuple(ref)) for document, ref in zip(documents, info["refs"])
        )
    return dict(reads)


def test_window_coverage_and_resume(training_shards, monkeypatch):
    opts = dict(shuffle_buffer_size=9, shuffle_active_groups=3)
    ranks = [read_document_epochs(training_shards, monkeypatch, r, 2, **opts) for r in range(2)]
    for epoch in (1, 2):
        docs = [int(doc) for rank in ranks for doc, ref in rank[epoch]]
        assert sorted(docs) == list(range(1, 26))
    assert len({ref[1:3] for _, ref in ranks[0][1][:5]}) > 1
    batches = read_batches(make_loader(training_shards, **opts), 30)
    for _, _, snapshot in batches:
        metrics = snapshot["batch_metrics"]
        assert metrics["packed_adjacent_pairs"] == max(0, metrics["documents_started"] - 1)
        assert 0 <= metrics["packed_same_group_pairs"] <= metrics["packed_adjacent_pairs"]
    i = next(i for i, (_, _, state) in enumerate(batches) if "window_offset" in state["cursor"])
    state = json.loads(json.dumps(batches[i][2]))
    resumed = read_batches(make_loader(training_shards, state, **opts), 12)
    assert [b[:2] for b in resumed] == [b[:2] for b in batches[i:i+12]]
    with pytest.raises(ValueError, match="shuffle_algorithm"):
        next(make_loader(training_shards, state))


def expected_physical_ref(document):
    document_id = int(document)
    if document_id <= 15:
        offset = document_id - 1
        return 0, offset // 5, offset % 5
    offset = document_id - 16
    return 1, offset // 5, offset % 5


def test_shuffled_raw_reads_cover_each_epoch_once_across_ranks(training_shards, monkeypatch):
    rank_reads = [
        read_document_epochs(training_shards, monkeypatch, rank, 2, epochs=3)
        for rank in range(2)
    ]
    expected_documents = {str(document) for document in range(1, 26)}
    for epoch in (1, 2, 3):
        combined = [item for reads in rank_reads for item in reads[epoch]]
        assert len(combined) == len(expected_documents)
        assert {document for document, _ in combined} == expected_documents
        assert len({ref for _, ref in combined}) == len(expected_documents)
        for document, ref in combined:
            assert ref == (epoch, *expected_physical_ref(document))

    # Reconstruct global group order from the round-robin rank allocation.
    global_group_orders = []
    for epoch in (1, 2, 3):
        groups_by_rank = []
        for reads in rank_reads:
            groups = list(dict.fromkeys((ref[1], ref[2]) for _, ref in reads[epoch]))
            groups_by_rank.append(groups)
        global_group_orders.append([
            groups_by_rank[position % 2][position // 2] for position in range(5)
        ])
    assert any(
        [file_index for file_index, _ in groups]
        != sorted(file_index for file_index, _ in groups)
        for groups in global_group_orders
    )

    # Each rank reproduces its own order; changing the epoch or seed changes it.
    repeat = read_document_epochs(training_shards, monkeypatch, 0, 2, epochs=3)
    assert repeat == rank_reads[0]
    assert any(
        [document for document, _ in rank_reads[rank][1]]
        != [document for document, _ in rank_reads[rank][2]]
        for rank in range(2)
    )
    different_seed = read_document_epochs(training_shards, monkeypatch, 0, 2, seed=99)
    assert [document for document, _ in different_seed[1]] != [
        document for document, _ in rank_reads[0][1]
    ]


@pytest.mark.parametrize(("rank", "world_size"), [(0, 1), (0, 2), (1, 2)])
def test_resume_replays_current_batch_and_following_batches(training_shards, monkeypatch, rank, world_size):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (world_size > 1, rank, rank, world_size))

    continuous = read_batches(make_loader(training_shards), 26)
    assert {state["pq_idx"] for _, _, state in continuous} == {0, 1}
    assert max(state["epoch"] for _, _, state in continuous) > 1

    for start in (0, 2, 11, 20):
        state = json.loads(json.dumps(continuous[start][2]))
        resumed = read_batches(make_loader(training_shards, state), 6)
        assert [batch[:2] for batch in resumed] == [batch[:2] for batch in continuous[start:start + 6]]

        # A second interruption after resuming must still reproduce the prefetched batch.
        resumed_state = json.loads(json.dumps(resumed[2][2]))
        resumed_again = read_batches(make_loader(training_shards, resumed_state), 3)
        assert [batch[:2] for batch in resumed_again] == [batch[:2] for batch in continuous[start + 2:start + 5]]


def test_resume_rejects_older_dataloader_states(training_shards, monkeypatch):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))
    _, _, state = next(make_loader(training_shards))

    for old_state in ({"pq_idx": 0, "rg_idx": 0, "epoch": 1}, {**state, "version": 1}):
        with pytest.raises(ValueError):
            next(make_loader(training_shards, old_state))


def test_resume_replays_zero_target_batch_before_next_shuffled_epoch(tmp_path, monkeypatch):
    class OneTokenDocument(SyntheticTokenizer):
        def encode(self, documents, *, prepend, num_threads):
            return [[prepend, int(document)] for document in documents]

    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": [None, "7"]}), train / "tiny.parquet", row_group_size=1)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 0, 0, 2))

    def loader(state=None):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            OneTokenDocument(), 1, 1, "train", tokenizer_batch_size=1,
            device="cpu", resume_state_dict=state, buffer_size=1, data_dir=tmp_path,
            shuffle_seed=1, bad_sample_policy="skip",
        )

    uninterrupted = read_batches(loader(), 12)
    assert [batch[1] for batch in uninterrupted[:2]] == [[[-1]], [[7]]]
    assert any(y == [[-1]] for _, y, _ in uninterrupted[2:])
    legacy_first = {key: value for key, value in uninterrupted[0][2].items()
                    if key != "read_epoch_progress"}
    with pytest.raises(ValueError, match="read epoch progress"):
        next(loader(legacy_first))
    for index, (_, _, state) in enumerate(uninterrupted[:8]):
        resumed = read_batches(loader(json.loads(json.dumps(state))), 4)
        assert [batch[:2] for batch in resumed] == [
            batch[:2] for batch in uninterrupted[index:index + 4]
        ]
        assert [batch[2]["bad_sample_stats"] for batch in resumed] == [
            batch[2]["bad_sample_stats"] for batch in uninterrupted[index:index + 4]
        ]


def test_resume_replays_buffer_with_cross_epoch_duplicate_refs(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["1", "2"]}), train / "tiny.parquet", row_group_size=2)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))

    def tiny_loader(state=None):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            SyntheticTokenizer(), 1, 1, "train", tokenizer_batch_size=1,
            device="cpu", resume_state_dict=state, buffer_size=5,
            data_dir=tmp_path, shuffle_seed=42,
        )

    continuous = read_batches(tiny_loader(), 12)
    duplicate_index = None
    for index, (_, _, state) in enumerate(continuous):
        epochs_by_physical_ref = defaultdict(set)
        for source_epoch, pq_idx, rg_idx, row_idx in state["buffer"]:
            epochs_by_physical_ref[pq_idx, rg_idx, row_idx].add(source_epoch)
        if any(len(epochs) > 1 for epochs in epochs_by_physical_ref.values()):
            duplicate_index = index
            break
    assert duplicate_index is not None

    state = json.loads(json.dumps(continuous[duplicate_index][2]))
    resumed = read_batches(tiny_loader(state), 6)
    assert [batch[:2] for batch in resumed] == [
        batch[:2] for batch in continuous[duplicate_index:duplicate_index + 6]
    ]

    # The next unread row may already belong to a new epoch while older
    # documents are still waiting in the Best Fit buffer.
    boundary_index = next((
        index for index, (_, _, candidate) in enumerate(continuous[:-3])
        if candidate["buffer"]
        and candidate["cursor"]["row_pos"] == 0
        and candidate["cursor"]["epoch"] > min(ref[0] for ref in candidate["buffer"])
    ), None)
    assert boundary_index is not None
    boundary_state = json.loads(json.dumps(continuous[boundary_index][2]))
    boundary_resumed = read_batches(tiny_loader(boundary_state), 4)
    assert [batch[:2] for batch in boundary_resumed] == [
        batch[:2] for batch in continuous[boundary_index:boundary_index + 4]
    ]


def test_resume_rejects_changed_shuffle_seed(training_shards, monkeypatch):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))
    _, _, state = next(make_loader(training_shards, shuffle_seed=42))

    with pytest.raises(ValueError, match="shuffle_seed"):
        next(make_loader(training_shards, state, shuffle_seed=99))


def test_train_shuffle_does_not_advance_global_rng(training_shards, monkeypatch):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))
    python_state = random.getstate()
    torch_state = dataloader.torch.random.get_rng_state().clone()

    batches = dataloader._document_batches(
        "train", None, 2, data_dir=training_shards, shuffle_seed=42,
    )
    list(islice(batches, 10))

    assert random.getstate() == python_state
    assert dataloader.torch.equal(dataloader.torch.random.get_rng_state(), torch_state)


def test_validation_documents_keep_original_order_for_all_seeds(tmp_path, monkeypatch):
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": ["1", "2", "3", "4"]}), val / "first.parquet", row_group_size=2)
    pq.write_table(pa.table({"text": ["5", "6"]}), val / "second.parquet", row_group_size=2)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))

    def first_epoch(seed):
        batches = dataloader._document_batches(
            "val", None, 2, data_dir=tmp_path, shuffle_seed=seed,
        )
        return [next(batches) for _ in range(3)]

    first = first_epoch(42)
    assert first == first_epoch(99)
    assert [document for batch, _ in first for document in batch] == [
        "1", "2", "3", "4", "5", "6",
    ]


def test_train_requires_a_nonempty_group_per_rank(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["1", "2"]}), train / "only.parquet", row_group_size=2)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))

    batches = dataloader._document_batches(
        "train", None, 2, data_dir=tmp_path, shuffle_seed=42,
    )
    with pytest.raises(ValueError):
        next(batches)


@pytest.mark.parametrize(("rank", "world_size", "field"), [(1, 2, "rank"), (0, 1, "world_size")])
def test_resume_rejects_changed_rank_or_world_size(training_shards, monkeypatch, rank, world_size, field):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 0, 0, 2))
    _, _, state = next(make_loader(training_shards))

    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (world_size > 1, rank, rank, world_size))
    with pytest.raises(ValueError, match=field):
        next(make_loader(training_shards, state))


def test_resume_rejects_changed_dataset(training_shards, monkeypatch):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))
    _, _, state = next(make_loader(training_shards))
    pq.write_table(pa.table({"text": ["26"]}), training_shards / "train" / "third.parquet")

    with pytest.raises(ValueError, match="dataset_signature"):
        next(make_loader(training_shards, state))

@pytest.mark.parametrize("independent", [False, True])
def test_tail_snapshot_and_source_counts(tmp_path, independent):
    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": ["7", "8", "16", "24"]}), split / "tiny.parquet")
    batches = list(dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        SyntheticTokenizer(), 1, 5, "val", device="cpu", data_dir=tmp_path,
        buffer_size=4, independent_documents=independent, track_packed_refs=True))
    metrics = [batch[2]["batch_metrics"] for batch in batches]
    assert metrics[0]["pending_tail_tokens"] == 3
    assert metrics[-1]["pending_tail_tokens"] == 0
    assert sum(m["short_chunks"] for m in metrics) == 3
    assert not any(m["short_fragments"] or m["long_cropped_tokens"] for m in metrics)
    for batch in batches:
        state = batch[2]
        assert sum(r["supervised_tokens"] for r in state["packed_refs"]) == state["batch_metrics"]["supervised_tokens"]

@pytest.mark.parametrize("independent", [True, False])
@pytest.mark.parametrize("overlap", [0, 1, 3, 4])
def test_overlap_targets_mix_and_replay(tmp_path, independent, overlap):
    class Tokens(SyntheticTokenizer):
        def encode(self, documents, *, prepend, num_threads):
            return [[prepend, *map(int, d.split())] for d in documents]

    split = tmp_path / "val"
    split.mkdir()
    docs = [range(1, 14), range(14, 16), range(16, 25), range(25, 26)]
    pq.write_table(pa.table({"text": [" ".join(map(str, d)) for d in docs]}), split / "mix.parquet")

    def load(state=None, **opts):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            Tokens(), 1, 5, "val", device="cpu", data_dir=tmp_path, buffer_size=4,
            tokenizer_batch_size=4, track_packed_refs=True, independent_documents=independent,
            resume_state_dict=state, **opts)

    def consume(loader):
        return [(x.tolist()[0], y.tolist()[0], state) for x, y, state, *_ in loader]

    batches = consume(load(context_overlap=overlap, long_doc_fraction=0.6))
    assert sorted(t for _, y, _ in batches for t in y if t > 0) == list(range(1, 26))
    assert sum(s["batch_metrics"]["source_body_tokens_accepted"] for _, _, s in batches) == 25
    debt = 0
    for x, y, state in batches:
        m = state["batch_metrics"]
        debt += m["pending_tail_delta"]
        assert debt == m["pending_tail_tokens"] >= 0
        assert not (m["short_fragments"] or m["cropped_tokens"])
        assert sum(r["supervised_tokens"] for r in state["packed_refs"]) == sum(t >= 0 for t in y)
        assert m["omitted_history_tokens"] == sum(r["document_offset"] - 1 for r in state["packed_refs"])
        assert m["targets_with_omitted_history"] == sum(
            r["placed_tokens"] - 1 - r.get("overlap_tokens", 0)
            for r in state["packed_refs"] if r["document_offset"] > 1
        )
        assert m["omitted_history_token_target_pairs"] == sum(
            (r["document_offset"] - 1) * (r["placed_tokens"] - 1 - r.get("overlap_tokens", 0))
            for r in state["packed_refs"]
        )
        assert m["body_input_tokens"] == sum(t > 0 for t in x)
        assert m["packed_segment_bos_tokens"] == len(state["packed_refs"])
        for r in state["packed_refs"]:
            n = r.get("overlap_tokens", 0)
            if n:
                start = r["start"]
                assert n == overlap
                assert y[start:start+n] == [-1] * n
                first = y[start+n]
                assert x[start+1:start+n+1] == list(range(first-n, first))
    assert debt == 0
    assert sum(s["batch_metrics"]["long_body_tokens"] for _, _, s in batches) == 22
    checkpoint = json.loads(json.dumps(batches[1][2]))
    assert consume(load(checkpoint)) == batches[1:]
    with pytest.raises(ValueError, match="conflicts"):
        next(load(checkpoint, context_overlap=1 if overlap == 0 else 0))
    with pytest.raises(ValueError, match="context_overlap"):
        next(load(context_overlap=5))


@pytest.mark.parametrize("overlap", [0, 32, 128, 256, 512])
def test_long_document_history_accounting(tmp_path, overlap):
    class Tokens(SyntheticTokenizer):
        def encode(self, documents, *, prepend, num_threads):
            return [[prepend, *range(1, int(text) + 1)] for text in documents]

    length, window = 2600, 1024
    split = tmp_path / "val"
    split.mkdir()
    pq.write_table(pa.table({"text": [str(length)]}), split / "tiny.parquet")
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        Tokens(), 1, window, "val", device="cpu", data_dir=tmp_path,
        buffer_size=1, context_overlap=overlap,
    )
    seen = 0
    for inputs, targets, state in loader:
        replay = min(seen, overlap)
        fresh = min(length - seen, window - replay)
        omitted = seen - replay
        assert inputs[0, 1:1 + replay].tolist() == list(range(seen - replay + 1, seen + 1))
        assert targets[0, :replay].tolist() == [-1] * replay
        assert targets[0, replay:replay + fresh].tolist() == list(range(seen + 1, seen + fresh + 1))
        assert targets[0, replay + fresh:].eq(-1).all()
        metrics = state["batch_metrics"]
        assert metrics["omitted_history_tokens"] == omitted
        assert metrics["omitted_history_token_target_pairs"] == omitted * fresh
        assert metrics["targets_with_omitted_history"] == (fresh if omitted else 0)
        assert metrics["cropped_tokens"] == 0
        seen += fresh
    assert seen == length


@pytest.mark.parametrize("fraction", [0.25, 0.75])
def test_length_buckets_control_fresh_body_share(tmp_path, fraction):
    split = tmp_path / "val"
    split.mkdir()
    # Four-token short docs fill a row, eight-token long docs need two rows.
    pq.write_table(pa.table({"text": ["3", "7"] * 64}), split / "mix.parquet")
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        SyntheticTokenizer(), 4, 4, "val", device="cpu", data_dir=tmp_path,
        buffer_size=128, tokenizer_batch_size=128, long_doc_fraction=fraction)
    metrics = [s["batch_metrics"] for _, _, s in islice(loader, 8)]
    loader.close()
    # An oldest-first turn at the end can move the result by one row.
    assert abs(sum(m["long_body_tokens"] for m in metrics) - 128 * fraction) <= 4
