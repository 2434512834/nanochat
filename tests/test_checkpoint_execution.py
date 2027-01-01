import pytest

from nanochat.checkpoint_execution import (
    EXECUTION_VERSION_FIELD, STAGE_RESUME_VERSION, TRAINING_EXECUTION_VERSION, validate_training_execution,
)


@pytest.mark.parametrize("options, option", [
    ({"recompute": "alternate"}, "recompute"),
    ({"mtp_block_attention": True}, "mtp_block_attention"),
    ({"kd_chunk_size": 64}, "kd_chunk_size"),
    ({"loss_chunk_size": False}, "loss_chunk_size"),
    ({"fa2_mode": "full", "fa2_chunk_size": 96}, "fa2_mode"),
    ({"replay_chunk_size": 8}, "replay_chunk_size"),
])
def test_retired_execution_rejects_options_even_when_disabled(options, option):
    with pytest.raises(ValueError, match=option):
        validate_training_execution({EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION, "user_config": options})
    with pytest.raises(ValueError, match=option):
        validate_training_execution({"user_config": options}, publishing=True)


@pytest.mark.parametrize("marker", [{}, {EXECUTION_VERSION_FIELD: True}, {EXECUTION_VERSION_FIELD: 0}])
def test_checkpoint_with_optimizer_requires_current_execution_marker(marker):
    with pytest.raises(ValueError, match="Unsupported training execution version"):
        validate_training_execution(marker)


def test_current_execution_contract_can_be_published_and_read():
    contract = {"version": STAGE_RESUME_VERSION, "attention": {"policy": "sdpa"},
                "training": {"settings": {"micro_batch": 2}}}
    options = {"stage_resume": {"contract": contract}}
    validate_training_execution(options, publishing=True)
    validate_training_execution({**options, EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION})


@pytest.mark.parametrize(("contract", "message"), [
    ({"version": 1, "attention": {"policy": "sdpa"}}, "Unsupported stage resume version"),
    ({"version": STAGE_RESUME_VERSION}, "has no attention policy"),
])
def test_retired_stage_resume_contracts_are_rejected(contract, message):
    options = {"stage_resume": {"contract": contract}, EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION}
    with pytest.raises(ValueError, match=message):
        validate_training_execution(options)


def test_disabled_replay_setting_is_read_only_and_scoped_to_continual():
    config = {"replay_chunk_size": 0}
    metadata = {EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION, "continual": {"contract": {"config": config}}}
    validate_training_execution(metadata)
    assert config == {"replay_chunk_size": 0}
    with pytest.raises(ValueError, match="replay_chunk_size"):
        validate_training_execution(metadata, publishing=True)
    with pytest.raises(ValueError, match="replay_chunk_size"):
        validate_training_execution(dict(metadata, user_config=config))
    for value in (False, 0.0, None, "0", 1, -1):
        config["replay_chunk_size"] = value
        with pytest.raises(ValueError, match="replay_chunk_size"):
            validate_training_execution(metadata)
