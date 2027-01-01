"""Deferred WSL tests for the long-context diagnostics."""

from dataclasses import replace
from pathlib import Path
import random

import pytest

from eval.context_curriculum import judge, probe, problem, validate_checks
from eval.zh_context import summary_case
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_context import extension_args, resources
from test_checkpoint_manager import make_tokenizer, small_config


def settings():
    return parse_training_row(Path("configs/training/zh_context.json").read_bytes())


@pytest.mark.parametrize("kind", ["multi", "update"])
def test_context_probes_are_full_and_do_not_crop_evidence(kind):
    tok = make_tokenizer()
    a = probe(tok, 2048, 32, kind, 7)
    b = probe(tok, 2048, 32, kind, 7)
    assert a == b
    ids, answer, spans = a
    assert len(ids) == 2048 - 32 and len(spans) == 3
    parts, _, expected = problem(kind, random.Random(7))
    assert [tok.decode(ids[lo:hi]).strip() for lo, hi in spans] == parts
    assert answer == str(expected)
    if kind == "multi":
        assert len(answer) == 9
    else:
        assert answer in parts[1] and answer not in parts[2].split("申请了")[1]


def test_extra_threshold_is_independent_of_retrieval():
    cfg = dict(settings()["checks"], extra_tasks=["multi"])
    validate_checks(cfg)
    report = dict(supported=True, task="language", rows=[], scores=dict(
        head=1, middle=1, tail=1, language=1, binding=1, multi=0))
    assert judge({"2048": report}, {}, cfg) == ["2048:multi"]
    with pytest.raises(ValueError):
        validate_checks(dict(cfg, extra_tasks=["unknown"]))


def test_summary_requires_review_and_preserves_input():
    tok = make_tokenizer()
    ids, rubric = summary_case(tok, 2048, 192, 42)
    assert len(ids) == 2048 - 192
    prompt = tok.decode(ids[1:])
    assert all(item in prompt for item in rubric["sources"])
    assert prompt.endswith("摘要：")
    with pytest.raises(ValueError):
        summary_case(tok, 256, 230, 42)


def test_preflight_does_not_promote_extended_config():
    config = replace(small_config(make_tokenizer()), sequence_len=2048, compute_dtype="float32")
    cfg = settings()
    row = resources(config, 12288, cfg, "4060ti")
    assert config.sequence_len == 2048
    assert row["configuration"] == "IMPLEMENTED"
    assert row["inference"] == "BLOCKED" and row["understanding"] == "NOT VERIFIED"
    assert row["kv_bytes"] == 2 * 12288 * 32 * 4
    assert "--extend-context-to=12288" in extension_args(12288, cfg, Path("data"))
    assert resources(config, 2048, cfg, "3090")["inference"] == "NOT VERIFIED"
