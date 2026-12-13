"""Pinned-prefix, full-vocabulary precision comparison contracts."""

from argparse import Namespace
from dataclasses import asdict
import json
import math

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.fixed_eval import sha256_file
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from scripts.precision_compare import compare_logits, run, summarize_pairs


def test_identical_full_vocabulary_distribution_has_zero_kl_and_no_flip():
    logits = torch.tensor([0.2, 1.5, -0.3, 0.0])
    row = compare_logits(logits, logits.clone(), top_k=3)
    assert row["kl_reference_to_candidate"] == pytest.approx(0.0, abs=1e-15)
    assert row["reference_top_k"] == [1, 0, 3]
    assert row["candidate_top_k"] == [1, 0, 3]
    assert not row["top1_flip"]
    assert row["top_k_overlap_count"] == 3


def test_small_margin_flip_is_counted_separately_from_topk_overlap():
    first = compare_logits(torch.tensor([2.0, 1.95, 0.0, -1.0]),
                           torch.tensor([1.95, 2.0, 0.0, -1.0]),
                           top_k=2, small_margin=0.1)
    second = compare_logits(torch.tensor([4.0, 1.0, 0.0, -1.0]),
                            torch.tensor([4.0, 1.0, 0.0, -1.0]),
                            top_k=2, small_margin=0.1)
    summary = summarize_pairs([first, second], top_k=2)
    assert first["top1_flip"] and first["small_reference_margin"]
    assert first["top_k_overlap_count"] == 2
    assert summary["top1_flips"] == 1
    assert summary["small_margin_prefixes"] == 1
    assert summary["small_margin_top1_flips"] == 1
    assert summary["mean_top_k_overlap_fraction"] == 1.0


def test_nonfinite_logits_and_invalid_policy_fail_before_reporting():
    with pytest.raises(ValueError, match="nonfinite"):
        compare_logits(torch.tensor([1.0, 0.0]), torch.tensor([1.0, float("nan")]), top_k=2)
    with pytest.raises(ValueError, match="policy"):
        compare_logits(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), top_k=3)


@pytest.mark.parametrize("device,candidate", [
    ("cpu", "float32"),
    pytest.param("cuda", "bfloat16", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_single_checkpoint_pair_uses_pinned_fixed_suite(tmp_path, monkeypatch, device, candidate):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=128, vocab_size=tokenizer.get_vocab_size(),
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       window_pattern="L", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    checkpoint_dir = tmp_path / "base_checkpoints" / "pair"
    save_checkpoint(checkpoint_dir, 1, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=tokenizer)
    suite = tmp_path / "suite.jsonl"
    suite.write_text(json.dumps({
        "id": "copy_1", "domain": "copy", "slice": "fixed", "metric": "exact",
        "answer": "A", "messages": [{"role": "user", "content": "Hi"}],
    }) + "\n", encoding="utf-8")
    args = Namespace(source="base", model_tag="pair", step=1, suite=suite,
                     suite_sha256=sha256_file(suite), candidate=[candidate],
                     device=device, max_cases=1, top_k=2, small_margin=0.1,
                     attention_backend="sdpa")
    report = run(args)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "measurement_only"
    assert report["suite_case_count"] == 1
    assert report["candidates"][candidate]["status"] == "measured"
    summary = report["candidates"][candidate]["summary"]
    assert math.isfinite(summary["max_full_vocab_kl"])
    if candidate == "float32":
        assert summary["max_full_vocab_kl"] == pytest.approx(0.0, abs=1e-10)
        assert summary["top1_flips"] == 0
