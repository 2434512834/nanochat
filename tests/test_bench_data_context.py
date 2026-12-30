from argparse import Namespace
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from scripts.accept_real_cpt_cache import main as verify_real_cpt_cache
from scripts.accept_real_long_context import _coverage
from scripts.bench_data_context import _cases, _input, real_recall_probe, recall_probe
from scripts.train_retrieval_curriculum import _training_pool, pair_hash, pair_partitions
from tokenizer_test_helpers import make_tokenizer


class Recorder:
    def __init__(self):
        self.inputs = []

    def eval(self):
        return self

    def __call__(self, tokens, *, logits_mode):
        assert logits_mode == "last"
        self.inputs.append(tokens.clone())
        return torch.zeros(1, 1, 64, device=tokens.device)


def test_recall_probe_uses_matching_keys_and_independent_seeds():
    model = Recorder()
    fixed = recall_probe(model, 128, torch.device("cpu"), seed=43)
    repeated = recall_probe(model, 128, torch.device("cpu"), seed=43)
    held_out = recall_probe(model, 128, torch.device("cpu"), seed=917)
    assert fixed == repeated
    assert [(x["key"], x["expected"]) for x in fixed] != [
        (x["key"], x["expected"]) for x in held_out]
    for record, tokens in zip(fixed, model.inputs[:3]):
        offset = record["offset"]
        assert tokens[0, offset:offset + 3].tolist() == [63, record["key"], record["expected"]]
        assert tokens[0, -2:].tolist() == [63, record["key"]]


def test_retrieval_preserves_case_identity_across_lengths_and_correct_controls():
    background = torch.arange(512)
    depths = (0.0625, 0.5, 0.9375)
    keys, values = list(range(20)), list(range(20, 40))
    cases = _cases(background, 128, depths, 43, keys, values, 2, 3)
    longer = _cases(background, 256, depths, 43, keys, values, 2, 3)
    assert [(c["key"], c["expected"]) for c in cases] == [(c["key"], c["expected"]) for c in longer]
    case = cases[0]
    base = background[case["background_offset"]:case["background_offset"] + 128]
    pos = case["target_offset"]
    marker = 1024
    for control, expected_key, expected_value in (
        (None, case["key"], case["expected"]),
        ("same_key_new_value", case["key"], case["alternate_value"]),
        ("same_value_new_key", case["alternate_key"], case["expected"]),
        ("removed_target", case["key"], case["expected"]),
        ("switch_query", case["records"][1][1], case["records"][1][2]),
    ):
        tokens, key, value = _input(background, 128, case, marker, "cpu", control)
        assert (key, value) == (expected_key, expected_value)
        assert tokens[-2:].tolist() == [marker, key]
        assert tokens[pos:pos + 3].tolist() == (
            base[pos:pos + 3].tolist() if control == "removed_target" else
            [marker, case["key"], case["expected"]] if control == "switch_query" else
            [marker, key, value]
        )


def test_retrieval_dynamic_pairs_respect_fold_for_targets_distractors_and_controls():
    keys, values = list(range(48)), list(range(48, 96))
    splits = pair_partitions(keys, values, 68)
    assert len({pair_hash(part) for part in splits.values()}) == 3
    assert len(set().union(*splits.values())) == sum(map(len, splits.values())) == len(keys) * len(values)
    background = torch.arange(2048)
    for name, pairs in splits.items():
        make = lambda seed: _cases(background, 128, (.1, .5, .9), seed, keys, values, 2, 30,
                                   allowed_pairs=pairs)
        samples = make(94)
        assert samples == make(94) and samples != make(95)
        assert len({case["background_offset"] for case in samples}) > 1
        allowed = set(pairs)
        for case in samples:
            assert {(key, value) for _, key, value in case["records"]} <= allowed, name
            assert (case["key"], case["alternate_value"]) in allowed
            assert (case["alternate_key"], case["expected"]) in allowed


def test_real_checkpoint_short_gate_preserves_failure_and_does_not_run_longer(tmp_path):
    tokenizer = make_tokenizer(merges=False)
    model = GPT(GPTConfig(sequence_len=512, vocab_size=tokenizer.get_vocab_size(),
                          n_layer=1, n_embd=32, n_head=1, n_kv_head=1))
    model.init_weights()
    with torch.no_grad():
        # Output token 0 cannot match the printable value pool.
        model.lm_head.weight.zero_()
    checkpoint = tmp_path / "checkpoint"
    checkpoint_id = save_checkpoint(checkpoint, 7, model.state_dict(), None,
                                    bind_model_config(model.config), tokenizer=tokenizer)
    train, val = tmp_path / "train.parquet", tmp_path / "val.parquet"
    pq.write_table(pa.table({"text": ["a fast river. " * 100]}), train)
    pq.write_table(pa.table({"text": ["an open hill. " * 100]}), val)
    args = Namespace(checkpoint_dir=checkpoint, checkpoint_step=7, checkpoint_id=checkpoint_id,
                     background_parquet=train, held_out_parquet=val, device="cpu", compute_dtype="float32",
                     model_config=None, tokenizer=None, attention_backend="sdpa", distractors=2,
                     depths=(0.0625, 0.5, 0.9375), lengths=[128, 512], fixed_seed=43, held_out_seed=917,
                     sample_seed=1409, samples=30, min_accuracy=0.9, memorize_work=None)
    results = real_recall_probe(args)
    report = next(results)
    assert report["length"] == 128 and report["checkpoint_step"] == 7
    assert report["checkpoint_id"] == checkpoint_id
    assert report["independent"]["count"] == 30 and report["independent"]["hits"] == 0
    assert report["held_out_background"]["text_sha256"] != report["fixed_background"]["text_sha256"]
    assert report["passed"] is False
    with pytest.raises(ValueError, match="length 128"):
        next(results)
    args.test_background_parquet = val
    with pytest.raises(ValueError, match="must differ from both fixed and held-out"):
        next(real_recall_probe(args))
    args.test_background_parquet = tmp_path / "test.parquet"
    pq.write_table(pa.table({"text": ["a distant orchard. " * 100]}), args.test_background_parquet)
    independent = next(real_recall_probe(args))
    assert independent["independent_background"]["text_sha256"] not in {
        independent["fixed_background"]["text_sha256"], independent["held_out_background"]["text_sha256"],
    }
    assert independent["minimum_accuracy"] == 0.9
    args.checkpoint_id = "some-other-checkpoint"
    with pytest.raises(ValueError, match="Checkpoint ID"):
        next(real_recall_probe(args))


def test_curriculum_training_pool_excludes_fixed_probe_tokens():
    tokens = list(range(28))
    reserved = {1, 9, 16, 18}
    trained = _training_pool(tokens, reserved, 16, random.Random(42))
    assert len(set(trained)) == 16 and not (reserved & set(trained))
    with pytest.raises(ValueError, match="leave independent tokens"):
        _training_pool(tokens, reserved, 23, random.Random(42))


def test_successful_source_coverage_counts_reused_offsets_across_epochs():
    def row(*specs):
        fragments = [{"ref": [epoch, 7, 0, 0], "document_offset": offset,
                      "supervised_tokens": count, "original_tokens": 11}
                     for epoch, offset, count in specs]
        return {"source_intervals": fragments, "valid_targets": sum(x[2] for x in specs)}

    rows = [row((1, 1, 8)), row((1, 9, 2), (2, 1, 6))]
    coverage = _coverage(rows)
    assert coverage["source_coverage"] == 1
    assert coverage["unique_source_target_offsets"] == 10
    assert coverage["repeated_source_target_offsets"] == 6
    assert coverage["valid_targets"] == 16
    assert coverage["epochs"] == [1, 2]
    assert [r["longest_contiguous_supervised_tokens"] for r in rows] == [8, 6]


def test_real_cpt_cache_restores_the_next_unconsumed_batch(tmp_path):
    dataset = tmp_path / "data"
    for split, text in (("train", "a fast river. " * 15), ("val", "an open hill. " * 15)):
        (dataset / split).mkdir(parents=True)
        pq.write_table(pa.table({"text": [text]}), dataset / split / "source.parquet")
    tokenizer = tmp_path / "tokenizer"
    make_tokenizer(merges=False).save(tokenizer)
    work = tmp_path / "acceptance"
    for mode in ("off", "miss", "hit", "resume", "verify"):
        verify_real_cpt_cache(["--work", str(work), "--length", "64", "--data", str(dataset),
                               "--tokenizer", str(tokenizer), "--mode", mode])
    result = json.loads((work / "result.json").read_bytes())
    assert result["passed"] is True
    assert result["modes"]["off"]["batches"][0]["packed_refs"][0]["document_offset"] == 1
    assert result["modes"]["resume"]["batches"][0]["packed_refs"][0]["document_offset"] == 65
    assert result["modes"]["miss"]["cache"]["encoded_count"] == 1
    assert result["modes"]["hit"]["cache"]["encoded_count"] == 0
