"""Cheap checks for training launch configuration before GPU/data setup."""

import pytest

from nanochat.training_config import (
    accumulation_plan, head_layout, validate_distributed_launch, validate_sft_context_length,
)


@pytest.mark.parametrize(
    "depth, aspect_ratio, head_dim, kv_heads, expected",
    [
        (20, 64, 128, 2, (1280, 10, 2)),
        (12, 64, 128, None, (768, 6, 6)),
        (5, 65, 128, 1, (384, 3, 1)),
    ],
)
def test_head_layout_preserves_model_width(depth, aspect_ratio, head_dim, kv_heads, expected):
    assert head_layout(depth, aspect_ratio, head_dim, kv_heads) == expected


def test_head_layout_rejects_incompatible_gqa_before_model_creation():
    with pytest.raises(ValueError, match="must divide 3 query heads"):
        head_layout(5, 65, 128, 2)


def test_flops_budget_never_rounds_up():
    from nanochat.training_config import flops_budget_steps
    assert flops_budget_steps(1080.0, 10, 10) == 10
    assert flops_budget_steps(1000.0, 10, 10) == 10
    assert flops_budget_steps(99.9, 10, 10) == 0


def test_accumulation_plan_counts_global_tokens():
    assert accumulation_plan(8192, 2, 256, 8) == (512, 4096, 2)


def test_accumulation_plan_suggests_nearby_valid_batch_sizes():
    with pytest.raises(ValueError, match=r"nearby valid value\(s\): 8192 or 12288"):
        accumulation_plan(9000, 2, 256, 8)
    with pytest.raises(ValueError, match=r"nearby valid value\(s\): 4096"):
        accumulation_plan(1000, 2, 256, 8)


@pytest.mark.parametrize("value", [0, -1])
def test_accumulation_plan_rejects_nonpositive_effective_dimensions(value):
    with pytest.raises(ValueError, match="must be a positive integer"):
        accumulation_plan(8192, value, 256, 8)


def test_distributed_launch_checks_complete_valid_rank_tuple():
    assert validate_distributed_launch({}, "cpu") == 1
    assert validate_distributed_launch({"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "8"}, "cuda") == 8
    with pytest.raises(ValueError, match="together"):
        validate_distributed_launch({"RANK": "0", "WORLD_SIZE": "8"}, "cuda")
    with pytest.raises(ValueError, match="valid nonnegative ranks"):
        validate_distributed_launch({"RANK": "8", "LOCAL_RANK": "0", "WORLD_SIZE": "8"}, "cuda")
    with pytest.raises(ValueError, match="requires CUDA"):
        validate_distributed_launch({"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"}, "cpu")


def test_sft_context_can_be_shorter_than_checkpoint_capacity():
    validate_sft_context_length(1, 2048)
    validate_sft_context_length(512, 2048)
    validate_sft_context_length(2048, 2048)
    with pytest.raises(ValueError, match="between 1 and checkpoint model context 2048"):
        validate_sft_context_length(0, 2048)
    with pytest.raises(ValueError, match="between 1 and checkpoint model context 2048"):
        validate_sft_context_length(4096, 2048)


@pytest.mark.parametrize("launch_args, expected_error", [
    (["--max-seq-len=128", "--device-batch-size=2", "--total-batch-size=257"],
     "nearby valid value(s): 256 or 512"),
    (["--max-seq-len=1", "--device-batch-size=1", "--total-batch-size=1"],
     "--max-seq-len must be at least 2"),
    (["--max-seq-len=8", "--device-batch-size=1", "--total-batch-size=8", "--target-flops=1"],
     "yields zero optimizer steps"),
    (["--max-seq-len=8", "--device-batch-size=1", "--total-batch-size=8",
      "--target-param-data-ratio=0.000001"],
     "yields zero optimizer steps"),
])
def test_base_rejects_bad_schedule_before_allocating_model(
    monkeypatch, tmp_path, capsys, launch_args, expected_error,
):
    # Exercise schedule validation, independent of the host's offline data cache.
    monkeypatch.delenv("NANOCHAT_OFFLINE", raising=False)
    import runpy
    import sys

    from nanochat.gpt import GPT
    import nanochat.tokenizer as tokenizer_module

    class MinimalTokenizer:
        def to_snapshot_bytes(self):
            return b"preflight-test-tokenizer"

        def get_vocab_size(self):
            return 32

        def get_special_tokens(self):
            return []

        def decode_single_token_bytes(self, _token_id):
            return b"x"

    monkeypatch.setattr(tokenizer_module, "get_tokenizer", lambda: MinimalTokenizer())
    monkeypatch.setattr(GPT, "to_empty", lambda *args, **kwargs: pytest.fail("GPU/CPU weights allocated before batch validation"))
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "scripts.base_train", "--device-type=cpu", "--attention-backend=sdpa",
        "--depth=4", "--eval-every=-1", "--eval-tokens=0", *launch_args,
    ])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("scripts.base_train", run_name="__main__")
    assert error.value.code == 2
    assert expected_error in capsys.readouterr().err
