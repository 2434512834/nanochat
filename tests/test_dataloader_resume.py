import json
from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat import dataloader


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


def make_loader(data_dir, state=None):
    return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        SyntheticTokenizer(), 2, 6, "train", tokenizer_batch_size=2,
        device="cpu", resume_state_dict=state, buffer_size=4, data_dir=data_dir,
    )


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


@pytest.mark.parametrize(("rank", "first_token"), [(0, 11), (1, 16)])
def test_resume_legacy_cursor_starts_at_next_round(training_shards, monkeypatch, rank, first_token):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, rank, rank, 2))

    def make_small_loader(state):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            SyntheticTokenizer(), 1, 1, "train", tokenizer_batch_size=1,
            device="cpu", resume_state_dict=state, buffer_size=1, data_dir=training_shards,
        )

    legacy_state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}
    batches = read_batches(make_small_loader(legacy_state), 3)
    assert batches[0][:2] == ([[0]], [[first_token]])
    state = json.loads(json.dumps(batches[0][2]))
    assert state["version"] >= 1
    resumed = read_batches(make_small_loader(state), 3)
    assert [batch[:2] for batch in resumed] == [batch[:2] for batch in batches]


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
