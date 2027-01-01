from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts.reasoning_run import check_pretrain_overlap, read_config, require_finite
from data.arithmetic_keys import expression_keys


def test_smoke_and_pilot_use_the_config_loader():
    root = Path(__file__).resolve().parents[1]
    smoke = read_config(root / "configs/training/reasoning_smoke.yaml")
    pilot = read_config(root / "configs/training/reasoning_pilot.yaml")
    assert smoke.sft_steps < pilot.sft_steps
    assert smoke.vocab_size == 13000
    assert smoke.answer_weights == (2.0,)
    assert pilot.answer_weights == (2.0, 4.0)
    assert pilot.sft_save_every == 20
    candidate = read_config(root / "configs/training/reasoning_a100_candidate.yaml")
    assert candidate.require_pinned_tokenizer and candidate.vocab_size == 13000
    assert candidate.answer_weights == (1.5, 2.0)


def test_heldout_exact_match_in_base_train_is_rejected(tmp_path):
    path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": ["你好世界", "给 １２ 支铅笔加上 ８ 支"]}), path)
    check_pretrain_overlap([path], [{"sample_id": "ok", "prompt": "给12支铅笔减去8支"}])
    with pytest.raises(ValueError, match="heldout"):
        check_pretrain_overlap([path], [{"sample_id": "heldout", "prompt": "给 12 支铅笔加上 8 支"}])


def test_embedded_commuted_equation_is_found_and_order_is_preserved(tmp_path):
    path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": ["前文描述山地。练习中 ００８ ＋ １２＝２０。另有一段说明。"]}), path)
    with pytest.raises(ValueError, match="heldout"):
        check_pretrain_overlap([path], [{"sample_id": "heldout", "prompt": "12 与 8 的和是多少？"}])
    report = check_pretrain_overlap([path], [{"sample_id": "different", "prompt": "12 减去 8"}])
    assert report["documents_scanned"] == report["parsed_operations"] == 1
    assert set(expression_keys("段落里的（负１２） × 4 与 3 除以 (−1)")) == {
        ("multiplication", -12, 4), ("division", 3, -1)}
    assert set(expression_keys("12 - 8")) != set(expression_keys("8 - 12"))
    assert not set(expression_keys("1 + 3.5 或 9.5 + 3.5 或未写出数字的同义问题。"))


def test_finite_gate_reports_nested_optimizer_state():
    require_finite({"weights": torch.tensor([1.0]), "step": 2}, "checkpoint")
    with pytest.raises(ValueError, match="checkpoint/state/0/moment"):
        require_finite({"state": [{"moment": torch.tensor([float("nan")])}]}, "checkpoint")
