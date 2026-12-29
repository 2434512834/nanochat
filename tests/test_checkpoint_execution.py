import copy

import pytest

from nanochat.checkpoint_execution import (
    EXECUTION_VERSION_FIELD, TRAINING_EXECUTION_VERSION, normalize_stage_contract, validate_training_execution,
)


def test_legacy_stage_migration_preserves_other_settings_and_input():
    old = {"version": 2, "training": {"settings": {"recompute": "off", "loss_chunk_size": 0,
                                                    "kd_chunk_size": 0, "micro_batch": 2}}}
    original = copy.deepcopy(old)
    validate_training_execution({"stage_resume": {"contract": old}})
    assert normalize_stage_contract(old) == {"version": 2, "training": {"settings": {"micro_batch": 2}}}
    assert old == original


@pytest.mark.parametrize("options, option", [
    ({"recompute": "alternate"}, "recompute"),
    ({"mtp_block_attention": True}, "mtp_block_attention"),
    ({"kd_chunk_size": 64}, "kd_chunk_size"),
    ({"loss_chunk_size": False}, "loss_chunk_size"),
    ({"fa2_mode": "chunked", "fa2_chunk_size": 256}, "fa2_mode"),
    ({"replay_chunk_size": 8}, "replay_chunk_size"),
])
def test_retired_execution_refuses_active_ambiguous_options(options, option):
    with pytest.raises(ValueError, match=option):
        validate_training_execution({"user_config": options})


def test_legacy_fa2_full_archive_does_not_activate_chunking():
    validate_training_execution({"user_config": {"fa2_mode": "full", "fa2_chunk_size": 96}})


@pytest.mark.parametrize("model, metadata, message", [
    ({"qsa_budget": 8}, {}, "historical sparse attention query layout"),
    ({"sequence_len": 9216}, {"training_policy": {"independent_documents": True, "attention_backend": "sdpa"}},
     "historical packed SDPA"),
])
def test_legacy_automatic_layout_requires_known_execution_version(model, metadata, message):
    old = dict(metadata, model_config=model)
    with pytest.raises(ValueError, match=message):
        validate_training_execution(old)
    validate_training_execution({**old, EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION})


def test_unknown_or_inconsistent_training_execution_version():
    with pytest.raises(ValueError, match="Unknown training execution version"):
        validate_training_execution({EXECUTION_VERSION_FIELD: True})
    with pytest.raises(ValueError, match="contains retired options"):
        validate_training_execution({EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION,
                                     "parallel": {"recompute": "off"}})
