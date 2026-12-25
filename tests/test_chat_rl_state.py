import copy
import json

import pytest
import torch

from scripts.chat_rl_state import (
    capture_training_rng, restore_training_rng, derive_rollout_seed,
    example_index, validate_resume_state, full_policy_kl,
    capture_parameter_samples, parameter_sample_update_ratio,
    policy_probe_hash, update_decision, parse_resume_launch_hint,
    partition_view_fingerprint, verify_sft_validation_partition,
)


PARTITION = {"version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
             "gsm8k": {"source_fingerprint": "a" * 64, "train_stop": 2}}


def test_rollout_seed_and_cursor_are_stable_and_cover_all_samples():
    values = [derive_rollout_seed(42, 3, 5, sampling_step) for sampling_step in range(4)]
    assert values == [3_045_931, 3_045_968, 3_046_005, 3_046_042]
    assert len(set(values)) == 4
    assert [example_index(1, 2, 5, cursor) for cursor in range(5)] == [1, 3, 1, 3, 1]
    with pytest.raises(ValueError, match="nonnegative"):
        derive_rollout_seed(42, -1, 5, 0)


def test_global_fair_cursor_covers_uneven_shards_before_repeating():
    assert [example_index(r, 2, 5, c, fair=True) for c in range(5) for r in range(2)] == list(range(5)) * 2


def test_collective_update_decision_has_zero_target_priority():
    assert update_decision(0, 0) == "zero_valid_targets"
    assert update_decision(4, 0) == "no_mixed_reward_group"
    assert update_decision(4, 1) is None
    with pytest.raises(ValueError, match="nonnegative"):
        update_decision(-1, 0)


def test_resume_state_rejects_counter_cursor_and_rank_mismatch():
    state = {
        "format_version": 3, "step": 3, "attempt_step": 3,
        "successful_update_step": 2, "num_attempts": 5,
        "base_seed": 42, "data_fingerprint": "dataset",
        "eval_data_fingerprint": "validation",
        "eval_fingerprint_lineage_verified": True,
        "validation_partition": PARTITION,
        "source_sft_partition": PARTITION,
        "rank_states": [
            {"rank": 0, "local_example_cursor": 6, "rng": {}},
            {"rank": 1, "local_example_cursor": 6, "rng": {}},
        ],
    }
    assert validate_resume_state(state, step=3, world_size=2, num_attempts=5,
                                 examples_per_rank=2, data_fingerprint="dataset",
                                 eval_data_fingerprint="validation",
                                 validation_partition=PARTITION) is True
    for change, message in (
        ({"attempt_step": 1}, "counters"),
        ({"successful_update_step": 4}, "counters"),
        ({"eval_fingerprint_lineage_verified": False}, "lineage"),
        ({"data_fingerprint": "changed"}, "fingerprint"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_resume_state(state | change, step=3, world_size=2,
                                  num_attempts=5, examples_per_rank=2,
                                  data_fingerprint="dataset",
                                  eval_data_fingerprint="validation",
                                  validation_partition=PARTITION)
    wrong_cursor = copy.deepcopy(state)
    wrong_cursor["rank_states"][1]["local_example_cursor"] = 5
    with pytest.raises(ValueError, match="rank 1"):
        validate_resume_state(wrong_cursor, step=3, world_size=2, num_attempts=5,
                              examples_per_rank=2, data_fingerprint="dataset",
                              eval_data_fingerprint="validation",
                              validation_partition=PARTITION)
    with pytest.raises(ValueError, match="validation data fingerprint differs"):
        validate_resume_state(state, step=3, world_size=2, num_attempts=5,
                              examples_per_rank=2, data_fingerprint="dataset",
                              eval_data_fingerprint="changed",
                              validation_partition=PARTITION)
    for missing in ("eval_data_fingerprint", "eval_fingerprint_lineage_verified"):
        malformed = {key: value for key, value in state.items() if key != missing}
        with pytest.raises(ValueError, match="validation data fingerprint|lineage marker"):
            validate_resume_state(malformed, step=3, world_size=2, num_attempts=5,
                                  examples_per_rank=2, data_fingerprint="dataset",
                                  eval_data_fingerprint="validation",
                                  validation_partition=PARTITION)


def test_legacy_rl_resume_is_rejected_after_dev_partition_change():
    state = {
        "format_version": 1, "step": 1, "attempt_step": 1,
        "successful_update_step": 0, "num_attempts": 2,
        "base_seed": 42, "data_fingerprint": "train",
        "rank_states": [{"rank": 0, "local_example_cursor": 1, "rng": {}}],
    }
    with pytest.raises(ValueError, match="predates the isolated train/dev protocol"):
        validate_resume_state(state, step=1, world_size=1, num_attempts=2,
                              examples_per_rank=1, data_fingerprint="train",
                              eval_data_fingerprint="current-dev",
                              validation_partition=PARTITION)


def test_rl_partition_fingerprint_and_sft_source_gate():
    source = "a" * 64
    train = partition_view_fingerprint(source, PARTITION, "train")
    dev = partition_view_fingerprint(source, PARTITION, "dev")
    assert len(train) == len(dev) == 64
    assert train != dev
    assert train != partition_view_fingerprint(source, PARTITION | {"shuffle_seed": 43}, "train")
    metadata = {"sft_resume": {"format_version": 3,
                               "data_fingerprint": "sft-data",
                               "config": {"validation_partition": PARTITION}}}
    assert verify_sft_validation_partition(metadata, PARTITION) is PARTITION
    for invalid in ({}, {"sft_resume": {"config": {}}}):
        with pytest.raises(ValueError, match="lacks v3 resume data identity"):
            verify_sft_validation_partition(invalid, PARTITION)
    with pytest.raises(ValueError, match="does not prove"):
        verify_sft_validation_partition(metadata, PARTITION | {"shuffle_seed": 43})
    for change in ({"format_version": 2}, {"data_fingerprint": ""},
                   {"data_fingerprint": "   "}):
        invalid = {"sft_resume": metadata["sft_resume"] | change}
        with pytest.raises(ValueError, match="lacks v3 resume data identity"):
            verify_sft_validation_partition(invalid, PARTITION)


def test_malformed_rl_resume_launch_hint_has_clear_error():
    for metadata in ([], None, {"precision_policy": [], "rl_resume": {}},
                     {"precision_policy": {}, "rl_resume": "bad"}):
        with pytest.raises(ValueError, match="JSON object|JSON objects"):
            parse_resume_launch_hint(metadata)
    assert parse_resume_launch_hint({"precision_policy": {"compute_dtype": "float32"},
                                     "rl_resume": {"format_version": 2}}) == (
        {"compute_dtype": "float32"}, {"format_version": 2},
    )


def test_full_policy_kl_is_directional_and_uses_complete_vocab():
    before = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    after = torch.tensor([[1.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    assert full_policy_kl(before, before.clone()) == pytest.approx(0.0, abs=1e-7)
    assert full_policy_kl(before, after) > 0
    assert full_policy_kl(before, after) != pytest.approx(full_policy_kl(after, before))
    with pytest.raises(ValueError, match="non-finite"):
        full_policy_kl(before, torch.full_like(after, float("nan")))


def test_parameter_probe_reports_bounded_sample_and_rng_roundtrip():
    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.Module()
            self.transformer.wte = torch.nn.Embedding(8, 4)
            self.transformer.h = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.lm_head = torch.nn.Linear(4, 8)

    model = SmallModel()
    samples = capture_parameter_samples(model, max_elements_per_tensor=3)
    assert len(samples) == 3
    assert parameter_sample_update_ratio(model, samples)["sampled_parameter_update_ratio"] == 0
    with torch.no_grad():
        model.lm_head.weight.view(-1)[0] += 0.5
    report = parameter_sample_update_ratio(model, samples)
    assert report["sampled_parameter_update_ratio"] > 0
    assert report["sampled_parameter_elements"] == 9

    torch.manual_seed(123)
    snapshot = json.loads(json.dumps(capture_training_rng("cpu")))
    expected = torch.rand(4)
    torch.rand(3)
    restore_training_rng(snapshot, "cpu")
    assert torch.equal(torch.rand(4), expected)
    assert len(policy_probe_hash([[1, 2], [3, 4]])) == 64
