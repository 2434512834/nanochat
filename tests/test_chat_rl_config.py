import pytest
from types import SimpleNamespace

from scripts.chat_rl_config import validate_sampling_config, validate_runtime_config


@pytest.mark.parametrize(("num_samples", "device_batch_size", "passes"), [
    (8, 8, 1),
    (16, 8, 2),
])
def test_valid_sampling_groups_use_all_requested_samples(num_samples, device_batch_size, passes):
    assert validate_sampling_config(num_samples, device_batch_size) == passes
    assert passes * device_batch_size == num_samples


@pytest.mark.parametrize(("num_samples", "device_batch_size", "message"), [
    (10, 8, "divisible"),
    (4, 8, "divisible"),
    (0, 8, "at least 2"),
    (1, 1, "at least 2"),
    (8, 0, "positive"),
])
def test_invalid_sampling_groups_fail_before_training(num_samples, device_batch_size, message):
    with pytest.raises(ValueError, match=message):
        validate_sampling_config(num_samples, device_batch_size)


def test_runtime_config_rejects_invalid_schedule_before_loading():
    valid = dict(num_epochs=1, examples_per_step=16, max_new_tokens=256,
                 eval_every=60, eval_examples=400, save_every=60,
                 max_no_signal_windows=16,
                 model_step=None, temperature=1.0, top_k=0,
                 embedding_lr=0.2, unembedding_lr=0.004, matrix_lr=0.02,
                 weight_decay=0.0, adamw_weight_decay=None, init_lr_frac=0.05)
    validate_runtime_config(SimpleNamespace(**valid), world_size=8)
    for changed, message in (
        ({"examples_per_step": 15}, "divisible"),
        ({"save_every": 0}, "save-every"),
        ({"max_no_signal_windows": 0}, "max-no-signal-windows"),
        ({"temperature": 0}, "temperature"),
        ({"temperature": float("nan")}, "finite"),
        ({"temperature": 0.8}, "full-policy"),
        ({"top_k": 50}, "full-policy"),
        ({"temperature": True}, "temperature"),
        ({"top_k": False}, "top-k"),
        ({"model_step": -1}, "model-step"),
        ({"embedding_lr": -1}, "embedding-lr"),
        ({"unembedding_lr": float("inf")}, "unembedding-lr"),
        ({"matrix_lr": float("nan")}, "matrix-lr"),
        ({"weight_decay": -0.5}, "weight-decay"),
        ({"adamw_weight_decay": float("inf")}, "adamw-weight-decay"),
        ({"init_lr_frac": float("nan")}, "init-lr-frac"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_runtime_config(SimpleNamespace(**(valid | changed)), world_size=8)
