from types import SimpleNamespace

import pytest

from nanochat.training_generation import preview_kwargs, training_context, training_generation
from scripts.training_cli import base_parser, sft_parser


def test_base_preview_uses_remaining_capacity_without_changing_training():
    args = base_parser().parse_args(["--max-seq-len=128", "--sample-context-len=16",
                                     "--sample-max-new-tokens=6", "--sample-tools=off"])
    config = SimpleNamespace(sequence_len=args.max_seq_len)
    policy = training_context(config, args.sample_context_len)
    settings = training_generation(args, "sample")
    assert preview_kwargs(settings, policy, 2)["max_tokens"] == 6
    assert preview_kwargs(settings, policy, 15)["max_tokens"] == 1
    assert preview_kwargs(settings, policy, 16) is None
    assert preview_kwargs(settings, policy, 18) is None
    assert settings.max_new_tokens == 6 and not settings.enable_tools
    assert config.sequence_len == 128
    with pytest.raises(ValueError):
        training_context(config, 129)


def test_sft_generation_and_precision_are_independent(monkeypatch):
    monkeypatch.setenv("NANOCHAT_INFER_DTYPE", "bfloat16")
    monkeypatch.setenv("NANOCHAT_TRAIN_DTYPE", "float32")
    args = sft_parser().parse_args(["--chatcore-max-new-tokens=37", "--chatcore-top-k=7",
                                    "--chatcore-temperature=0.25", "--chatcore-seed=3"])
    settings = training_generation(args, "chatcore")
    assert args.compute_dtype == "float32"
    assert (settings.max_new_tokens, settings.top_k, settings.temperature, settings.seed) == (37, 7, 0.25, 3)
    assert training_generation(base_parser().parse_args([]), "sample").max_new_tokens == 16
    assert training_generation(sft_parser().parse_args([]), "chatcore").max_new_tokens == 512
