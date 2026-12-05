import copy
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.data_loaders import dataloader


class RecordingTokenizer:
    def __init__(self):
        self.documents = []

    def get_bos_token_id(self):
        return 256

    def encode(self, documents, *, prepend, num_threads):
        assert documents and all(isinstance(doc, str) and doc.strip() for doc in documents)
        self.documents.extend(documents)
        return [[prepend, *doc.encode("utf-8")] for doc in documents]


def write_parquet(tmp_path, rows, *, row_group_size, value_type=None):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(
        pa.table(
            {"text": pa.array(rows, type=value_type if value_type is not None else pa.string())}
        ),
        path,
        row_group_size=row_group_size,
    )
    return str(path)


def document_batches(path, *, batch_size=4, resume=None, stats=None):
    return closing(
        dataloader._document_batches(
            "train",
            resume,
            batch_size,
            parquet_paths=[path],
            parquet_path_weights=[1],
            data_order_seed=42,
            read_stats=stats,
        )
    )


def packed_batches(path, tokenizer, resume=None):
    return closing(
        dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer,
            B=1,
            T=9,
            split="train",
            device="cpu",
            tokenizer_batch_size=4,
            buffer_size=3,
            parquet_paths=[path],
            parquet_path_weights=[1],
            data_order_seed=42,
            resume_state_dict=resume,
        )
    )


def set_rank(monkeypatch, rank):
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")


def test_filters_raw_batches_without_altering_valid_text_or_positions(tmp_path):
    kept = ["  中英 Hello\t\n", "23 + 19 = 42\n", "normal"]
    raw_batches = [
        [None, "", " ", "\t"],
        [kept[0], None, kept[1], "\n"],
        [kept[2], " \t\n", "", None],
    ]
    units = tuple((0, 0, start, start + 4) for start in range(0, 12, 4))
    schedule = dataloader._CompactWeightedSchedule(
        units, (1, 2, 3), 3, 3, data_order_seed=42, epoch=1
    )
    rows = [None] * 12
    for position, raw_batch in enumerate(raw_batches):
        _, _, start, stop = schedule[position]
        rows[start:stop] = raw_batch
    path = write_parquet(tmp_path, rows, row_group_size=12)
    stats = dataloader._parquet_read_counters()
    with document_batches(path, stats=stats) as batches:
        assert next(batches) == (kept[:2], (0, 0, 1, 1))
        assert next(batches) == (kept[2:], (0, 0, 1, 2))
        assert stats == {
            "source_rows": 12,
            "valid_documents": 3,
            "skipped_null": 3,
            "skipped_empty": 2,
            "skipped_whitespace": 4,
            "invalid_type": 0,
            "empty_batch_count": 1,
        }
        assert next(batches)[1][2] == 2


def test_packer_never_tokenizes_empty_batches_and_counts_only_kept_tokens(tmp_path):
    rows = [None, "", " ", "\t", "  中文 English\n", None, "", "\n"]
    path = write_parquet(tmp_path, rows, row_group_size=8)
    tokenizer = RecordingTokenizer()
    with packed_batches(path, tokenizer) as batches:
        for _ in range(4):
            _, _, state = next(batches)
    stats = state["parquet_read_stats"]
    assert stats["empty_batch_count"] > 0
    assert stats["valid_documents"] == state["documents_loaded"] == len(tokenizer.documents)
    assert set(tokenizer.documents) == {rows[4]}
    assert state["loaded_tokens"] == sum(
        1 + len(doc.encode("utf-8")) for doc in tokenizer.documents
    )


def test_all_empty_epoch_reports_exact_counts(tmp_path):
    path = write_parquet(tmp_path, [None, "", " ", "\t", "\n", None], row_group_size=6)
    stats = dataloader._parquet_read_counters()
    with document_batches(path, batch_size=2, stats=stats) as batches:
        with pytest.raises(ValueError, match=r"epoch 1 has no valid documents on rank 0/1"):
            next(batches)
    assert stats == {
        "source_rows": 6,
        "valid_documents": 0,
        "skipped_null": 2,
        "skipped_empty": 1,
        "skipped_whitespace": 3,
        "invalid_type": 0,
        "empty_batch_count": 3,
    }
    tokenizer = RecordingTokenizer()
    with packed_batches(path, tokenizer) as batches:
        with pytest.raises(ValueError, match="no valid documents"):
            next(batches)
    assert tokenizer.documents == []


def test_wrong_type_reports_original_file_and_row_indices(tmp_path):
    path = write_parquet(tmp_path, [None, None, None, 42], row_group_size=2, value_type=pa.int64())
    stats = dataloader._parquet_read_counters()
    with document_batches(path, batch_size=2, stats=stats) as batches:
        with pytest.raises(TypeError) as error:
            next(batches)
    assert path in str(error.value)
    assert "row_group=1 row_index=1 file_row_index=3" in str(error.value)
    assert "got int" in str(error.value)
    assert stats["invalid_type"] == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_ddp_consumes_only_assigned_raw_positions_across_epochs(tmp_path, monkeypatch, rank):
    set_rank(monkeypatch, rank)
    rows = [f"doc-{index}" if index not in (1, 6, 8) else None for index in range(9)]
    path = write_parquet(tmp_path, rows, row_group_size=9)
    units = tuple((0, 0, index, index + 1) for index in range(len(rows)))
    expected = []
    for epoch in (1, 2):
        schedule = dataloader._CompactWeightedSchedule(
            units, tuple(range(1, 10)), 9, 10, data_order_seed=42, epoch=epoch
        )
        for position in range(rank, 10, 2):
            _, _, index, _ = schedule[position]
            if rows[index] is not None:
                expected.append(([rows[index]], (0, 0, epoch, position)))
    with document_batches(path, batch_size=1) as batches:
        assert [next(batches) for _ in expected] == expected


@pytest.mark.parametrize("rank", [0, 1])
def test_ddp_resume_matches_packed_batches_and_filter_counters(tmp_path, monkeypatch, rank):
    set_rank(monkeypatch, rank)
    rows = [
        value
        for index in range(12)
        for value in (
            [None, "", " ", "\t"] if index == 3 else [f"中英 {index}", None, " ", f"{index}+42"]
        )
    ]
    path = write_parquet(tmp_path, rows, row_group_size=8)
    continuous_tokenizer = RecordingTokenizer()
    restored_tokenizer = RecordingTokenizer()
    with packed_batches(path, continuous_tokenizer) as continuous:
        for _ in range(8):
            _, _, state = next(continuous)
        consumed = len(continuous_tokenizer.documents)
        with packed_batches(path, restored_tokenizer, resume=copy.deepcopy(state)) as restored:
            for _ in range(30):
                inputs, targets, expected = next(continuous)
                xs, ys, actual = next(restored)
                assert xs.tolist() == inputs.tolist()
                assert ys.tolist() == targets.tolist()
                assert actual == expected
        assert expected["epoch"] > state["epoch"]
    assert restored_tokenizer.documents == continuous_tokenizer.documents[consumed:]


def test_resumed_epoch_with_only_empty_remaining_batches_can_advance(tmp_path):
    units = ((0, 0, 0, 1), (0, 0, 1, 2))
    schedule = dataloader._CompactWeightedSchedule(units, (1, 2), 2, 2, data_order_seed=42, epoch=1)
    rows = [None, None]
    rows[schedule[0][2]] = "valid"
    path = write_parquet(tmp_path, rows, row_group_size=2)
    with document_batches(path, batch_size=1) as continuous:
        assert next(continuous) == (["valid"], (0, 0, 1, 0))
        cursor = {"pq_idx": 0, "rg_idx": 0, "epoch": 1, "global_rg_position": 0}
        with document_batches(path, batch_size=1, resume=cursor) as restored:
            result = next(restored)
            assert result == next(continuous)
            assert result[1][2] == 2


def test_empty_ddp_rank_fails_without_consuming_another_ranks_rows(tmp_path, monkeypatch):
    set_rank(monkeypatch, 1)
    units = ((0, 0, 0, 1), (0, 0, 1, 2))
    schedule = dataloader._CompactWeightedSchedule(units, (1, 2), 2, 2, data_order_seed=42, epoch=1)
    rows = [None, None]
    rows[schedule[0][2]] = "rank zero"
    path = write_parquet(tmp_path, rows, row_group_size=2)
    with document_batches(path, batch_size=1) as batches:
        with pytest.raises(ValueError, match=r"epoch 1 has no valid documents on rank 1/2"):
            next(batches)


def test_older_snapshot_can_resume_without_filter_counters(tmp_path):
    path = write_parquet(tmp_path, ["  中英 Hello  ", None, "23 + 19 = 42", "\t"], row_group_size=4)
    with packed_batches(path, RecordingTokenizer()) as continuous:
        _, _, state = next(continuous)
        saved = dict(state)
        del saved["parquet_read_stats"]
        with packed_batches(path, RecordingTokenizer(), resume=saved) as restored:
            for _ in range(4):
                x, y, expected = next(continuous)
                xs, ys, actual = next(restored)
                assert (xs.tolist(), ys.tolist()) == (x.tolist(), y.tolist())
                assert actual["upstream_cursor"] == expected["upstream_cursor"]
                assert "parquet_read_stats" in actual


def test_mixture_target_accounting_continues_after_exact_resume(tmp_path):
    paths = [tmp_path / "shard_00000.parquet", tmp_path / "shard_00001.parquet"]
    for path, text in zip(paths, ("aaaaaaa", "bbbbbbb"), strict=True):
        pq.write_table(pa.table({"text": [text] * 4}), path, row_group_size=1)
    labels = {str(paths[0]): "a", str(paths[1]): "b"}

    def build(resume=None, tracked=True):
        return closing(dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            RecordingTokenizer(), B=1, T=3, split="train", device="cpu",
            tokenizer_batch_size=1, buffer_size=2, parquet_paths=paths,
            parquet_path_weights=[1, 2], data_order_seed=42,
            parquet_components=labels if tracked else None, resume_state_dict=resume,
        ))

    with build() as loader:
        valid_targets = 0
        saved = None
        for step in range(12):
            _, targets, state = next(loader)
            valid_targets += int((targets >= 0).sum())
            if step == 4:
                saved = state
        expected = state["component_attribution"]
        assert sum(expected["target_tokens"].values()) == valid_targets
        assert set(expected["target_tokens"]) == {"a", "b"}
        assert expected["unattributed_targets"] == 0

    with build(saved) as loader:
        for _ in range(7):
            _, _, state = next(loader)
        assert state["component_attribution"] == expected

    with build(tracked=False) as loader:
        _, _, legacy = next(loader)
    with build(legacy) as loader:
        _, _, state = next(loader)
        assert state["component_attribution"]["historical_nominal_tokens"] == 3
