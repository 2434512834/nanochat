from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.chat_sft_core import (
    ConversationPacker, effective_token_scale, lr_multiplier, validate_resume_metadata,
    resolve_sft_value,
    supervision_labels,
)


def conversation(index):
    length = 2 + index % 5
    return [index + 10] * length, [0] + [1] * (length - 1)


def make_packer(data, rank=0, world_size=1, batch_size=2, buffer_size=3, repeat=False,
                packing_policy="best_fit"):
    return ConversationPacker(
        data, lambda item: item, bos_token=1, row_capacity=8,
        batch_size=batch_size, rank=rank, world_size=world_size,
        buffer_size=buffer_size, repeat=repeat, packing_policy=packing_policy,
    )


def test_one_logical_epoch_covers_each_index_once_across_uneven_ranks():
    data = [conversation(i) for i in range(13)]
    covered = []
    for rank in range(4):
        packer = make_packer(data, rank=rank, world_size=4)
        batches = list(packer)
        ids = [item_id for batch in batches for item_id in batch.item_ids]
        assert len(ids) == len(set(ids))
        assert set(ids) == set(range(rank, len(data), 4))
        assert packer.fetched == len(ids)
        covered.extend(ids)
        for batch in batches:
            assert len(batch.rows) == len(batch.masks) == len(batch.document_ids) == 2
            assert all(len(row) == 8 for row in batch.rows)
            assert all(len(row) == 8 for row in batch.masks)
            assert all(len(row) == 8 for row in batch.document_ids)
            for mask_row, doc_row in zip(batch.masks, batch.document_ids):
                assert all(mask == 0 for mask, doc in zip(mask_row, doc_row) if doc == -1)
    assert Counter(covered) == Counter(range(len(data)))


def test_empty_rank_and_rejected_examples_terminate_and_are_accounted_for():
    data = [
        None,
        ([1] * 9, [0] + [1] * 8),  # overlong
        ([1, 2], [0, 0]),          # no supervised target
        conversation(3),
    ]
    batches = list(make_packer(data, batch_size=2, buffer_size=10))
    assert [item for batch in batches for item in batch.item_ids] == [3]
    packer = make_packer(data, rank=7, world_size=8)
    assert list(packer) == []
    assert packer.fetched == 0
    rejected = make_packer(data[:3], buffer_size=10)
    assert list(rejected) == []
    assert rejected.rejected == Counter({"empty": 1, "overlong": 1, "zero_target": 1})


def test_packing_audit_tracks_targets_padding_crop_and_rejection_source():
    def render(item):
        if item == "bad":
            return None
        return [1, 2, 3], [0, 1, 1], 5
    packer = ConversationPacker(
        ["bad", "good"], render, bos_token=1, row_capacity=8,
        batch_size=1, buffer_size=2,
        source_info=lambda index: {"source_row": index},
    )
    batch = next(packer)
    assert batch.item_ids == (1,)
    assert batch.item_target_counts == (2,)
    assert packer.input_tokens == 3
    assert packer.padding_tokens == 5
    assert packer.padding_input_tokens == 4
    assert packer.supervised_targets == 2
    assert packer.cropped_tokens == 5
    assert packer.rejection_records == [{
        "epoch": 0, "logical_id": 0, "reason": "no_complete_reply",
        "source": {"source_row": 0},
    }]


def test_per_item_supervised_tokens_match_final_packed_targets_and_source_labels():
    data = [([1, 2, 3], [0, 1, 1]), ([1, 4], [0, 1])]
    batch = next(make_packer(data, batch_size=1, buffer_size=2))
    assert sorted(batch.item_target_counts) == [1, 2]
    assert sum(batch.item_target_counts) == sum(batch.masks[0][1:]) == 3
    assert supervision_labels({"task": "MMLU", "task_instance": 3}) == (
        "MMLU", "MMLU:mixture_instance=3",
    )
    assert supervision_labels({"path": "/data/train.parquet"}) == (
        "LCCC", "/data/train.parquet",
    )


def test_packer_state_roundtrip_preserves_buffer_order():
    data = [conversation(i) for i in range(11)]
    original = make_packer(data, batch_size=1, buffer_size=4)
    first = next(original)
    state = original.state_dict()
    restored = make_packer(data, batch_size=1, buffer_size=4)
    restored.load_state_dict(json.loads(json.dumps(state)))
    assert [batch.item_ids for batch in original] == [batch.item_ids for batch in restored]
    assert first.item_ids


def test_repeating_all_invalid_source_yields_bounded_empty_batch():
    packer = make_packer([None, ([1, 2], [0, 0])], repeat=True)
    first = next(packer)
    assert first.item_ids == ()
    assert packer.fetched == 2
    assert packer.supervised_targets == 0


def test_one_invalid_rank_can_contribute_zero_while_another_has_targets():
    data = [None, conversation(1)]
    # The rank owning the invalid item yields a finite all-masked batch.
    ranks = [make_packer(data, rank=rank, world_size=2, repeat=True) for rank in range(2)]
    batches = [next(packer) for packer in ranks]
    assert sorted(len(batch.item_ids) for batch in batches) == [0, 1]
    assert sum(packer.supervised_targets for packer in ranks) > 0

def test_repeating_epochs_shuffle_reproducibly_without_rank_overlap():
    data = [conversation(i) for i in range(17)]
    per_epoch = defaultdict(list)
    for rank in range(3):
        packer = make_packer(data, rank=rank, world_size=3, repeat=True)
        local = defaultdict(list)
        for _ in range(30):
            batch = next(packer)
            for epoch, index in zip(batch.epoch_ids, batch.item_ids):
                if epoch < 2:
                    local[epoch].append(index)
                    per_epoch[epoch].append(index)
            if all(len(local[epoch]) == len(range(rank, len(data), 3)) for epoch in (0, 1)):
                break
        else:
            pytest.fail("repeating packer did not finish two logical epochs")
        assert packer.read_counts
        assert packer.packed_counts
    for epoch in (0, 1):
        assert Counter(per_epoch[epoch]) == Counter(range(len(data)))
    assert per_epoch[0] != per_epoch[1]


def test_repeating_state_roundtrip_preserves_epoch_permutation():
    data = [conversation(i) for i in range(9)]
    original = make_packer(data, rank=1, world_size=2, repeat=True)
    for _ in range(3):
        next(original)
    restored = make_packer(data, rank=1, world_size=2, repeat=True)
    restored.load_state_dict(json.loads(json.dumps(original.state_dict())))
    expected = [(batch.epoch_ids, batch.item_ids) for batch in (next(original) for _ in range(5))]
    actual = [(batch.epoch_ids, batch.item_ids) for batch in (next(restored) for _ in range(5))]
    assert actual == expected
    assert restored.read_counts == original.read_counts
    assert restored.packed_counts == original.packed_counts


def test_epoch_first_changes_update_windows_and_resumes_with_buffer():
    data = [([10 + i] * (i + 2), [0] + [1] * (i + 1)) for i in range(6)]

    def update_windows(policy):
        packer = make_packer(data, batch_size=1, buffer_size=100, repeat=True,
                             packing_policy=policy)
        by_epoch = defaultdict(list)
        for _ in range(20):
            window = [next(packer), next(packer)]
            epochs = {epoch for batch in window for epoch in batch.epoch_ids}
            for epoch in epochs:
                by_epoch[epoch].append(tuple(
                    item for batch in window for batch_epoch, item in
                    zip(batch.epoch_ids, batch.item_ids) if batch_epoch == epoch
                ))
            if all(sum(map(len, by_epoch[e])) >= 6 for e in (0, 1)):
                break
        return by_epoch

    old = update_windows("best_fit")
    new = update_windows("epoch_first")
    assert old[0] == old[1]
    assert new[0] != new[1]

    original = make_packer(data, batch_size=1, buffer_size=100, repeat=True,
                           packing_policy="epoch_first")
    next(original)
    state = json.loads(json.dumps(original.state_dict()))
    restored = make_packer(data, batch_size=1, buffer_size=100, repeat=True,
                           packing_policy="epoch_first")
    restored.load_state_dict(state)
    assert [(b.epoch_ids, b.item_ids) for b in (next(original) for _ in range(8))] == [
        (b.epoch_ids, b.item_ids) for b in (next(restored) for _ in range(8))
    ]
    with pytest.raises(ValueError, match="packing state"):
        make_packer(data, repeat=True, packing_policy="best_fit").load_state_dict(state)
    legacy = make_packer(data, repeat=True, packing_policy="best_fit")
    legacy_state = legacy.state_dict()
    del legacy_state["packing_policy"]
    make_packer(data, repeat=True, packing_policy="best_fit").load_state_dict(legacy_state)


def test_interrupted_resume_replays_identical_rank_windows():
    data = [conversation(i) for i in range(19)]
    def make_streams():
        return [make_packer(data, rank=rank, world_size=3, repeat=True) for rank in range(3)]
    def take_windows(streams, count):
        return [
            tuple(
                tuple((batch.epoch_ids, batch.item_ids) for batch in
                      (next(stream) for _ in range(2)))
                for stream in streams
            )
            for _ in range(count)
        ]
    uninterrupted = take_windows(make_streams(), 6)
    paused = make_streams()
    first = take_windows(paused, 3)
    states = json.loads(json.dumps([stream.state_dict() for stream in paused]))
    restored = make_streams()
    for stream, state in zip(restored, states):
        stream.load_state_dict(state)
    assert first + take_windows(restored, 3) == uninterrupted


def test_resume_requires_matching_data_config_scaler_and_optimizer_policy():
    packer = make_packer([conversation(0)])
    config = {"world_size": 1, "max_seq_len": 7}
    optimizer_groups = [{"kind": "muon", "initial_lr": 0.01, "weight_decay": 0.0}]
    state = {
        "format_version": 2, "step": 4, "data_fingerprint": "sha256",
        "config": config, "optimizer_groups": optimizer_groups,
        "scaler_state": {"scale": 128.0},
        "rank_states": [{
            "packer": packer.state_dict(),
            "backward_counts": {},
            "committed_counts": {},
            "task_target_counts": {},
            "source_target_counts": {},
        }],
    }
    assert validate_resume_metadata(state, 4, "sha256", config, 1, True, optimizer_groups)
    with pytest.raises(ValueError, match="configuration"):
        validate_resume_metadata(state, 4, "sha256", {"world_size": 2}, 1, True, optimizer_groups)
    with pytest.raises(ValueError, match="optimizer"):
        validate_resume_metadata(state, 4, "sha256", config, 1, True, [])
    with pytest.raises(ValueError, match="GradScaler"):
        validate_resume_metadata({**state, "scaler_state": None}, 4, "sha256", config, 1, True, optimizer_groups)


def test_resume_inherits_effective_context_and_batch_values():
    saved = {"max_seq_len": 512, "device_batch_size": 4, "total_batch_size": 8192}
    assert resolve_sft_value(None, 2048, None, saved, "max_seq_len") == 512
    assert resolve_sft_value(None, 32, None, saved, "device_batch_size") == 4
    assert resolve_sft_value(None, 524288, None, saved, "total_batch_size") == 8192
    assert resolve_sft_value(1024, 2048, None, saved, "max_seq_len") == 1024
    with pytest.raises(ValueError, match="missing"):
        resolve_sft_value(None, 2048, None, {}, "max_seq_len")


def test_committed_schedule_clamps_and_effective_token_scaling():
    assert lr_multiplier(0, 0, 0.5, 0) == 1
    assert lr_multiplier(0.5, 0, 0.5, 0) == 1
    assert lr_multiplier(0.75, 0, 0.5, 0) == 0.5
    assert lr_multiplier(1.1, 0, 0.5, 0) == 0
    scale = effective_token_scale(2, 100)
    # The optimizer AVG over ranks cancels the factor of world_size.
    assert (scale * 0 + scale * 100) / 2 == 1
    with pytest.raises(ValueError):
        effective_token_scale(2, 0)


def _gloo_short_window_worker(rank, init_file, result_dir):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        packer = make_packer([conversation(0)], rank=rank, world_size=2, batch_size=1)
        window = []
        for _ in range(3):
            batch = next(packer, None)
            any_batch = torch.tensor(int(batch is not None), dtype=torch.int32)
            dist.all_reduce(any_batch, op=dist.ReduceOp.MAX)
            if not any_batch.item():
                break
            window.append(batch)
        local_targets = sum(sum(mask[1:]) for batch in window if batch for mask in batch.masks)
        total_targets = torch.tensor(local_targets, dtype=torch.int64)
        dist.all_reduce(total_targets, op=dist.ReduceOp.SUM)
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        loss = parameter * (2.0 if local_targets else 0.0)
        (loss * effective_token_scale(2, total_targets.item())).backward()
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(2)  # the production optimizer uses AVG
        torch.optim.SGD([parameter], lr=0.1).step()
        Path(result_dir, f"rank{rank}.json").write_text(json.dumps({
            "window_length": len(window),
            "local_targets": local_targets,
            "grad": parameter.grad.item(),
            "weight": parameter.item(),
        }))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.name == "nt", reason="CPU Gloo worker test runs under Linux/WSL")
def test_cpu_gloo_empty_rank_and_short_final_accumulation(tmp_path):
    init_file = tmp_path / "gloo_init"
    mp.start_processes(
        _gloo_short_window_worker,
        args=(str(init_file), str(tmp_path)),
        nprocs=2, start_method="spawn",
    )
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert [result["window_length"] for result in results] == [1, 1]
    assert [result["local_targets"] for result in results] == [1, 0]
    assert all(result["grad"] == pytest.approx(2.0) for result in results)
    assert all(result["weight"] == pytest.approx(0.8) for result in results)
