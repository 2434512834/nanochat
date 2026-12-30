import pytest
import torch

from experiments.arithmetic.check_zh_add import assess, score
from experiments.arithmetic.common.generation import verify_generation_record
from experiments.arithmetic.common.model import build_model, load_state, save_state
from experiments.arithmetic.common.provenance import load_experiment, publish, resolve
from experiments.arithmetic.common.training import supervised_batch, supervised_loss
from experiments.arithmetic.zh_add import answer, encode_rows, examples
from nanochat.gpt import GPTConfig
from nanochat.tokenizer import RustBPETokenizer


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chinese_variable_lengths_match_unpadded_loss_and_update(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rows = examples([(1, 1), (9, 9), (37, 58), (99, 99), (100, 100)])
    tok = RustBPETokenizer.train_from_iterator(
        (row[field] for row in rows for field in ("prompt", "answer")), 512, mode="character")
    encoded = encode_rows(tok, rows, 128)
    assert len({len(y) for _, y in encoded}) >= 2
    bos, eos = tok.get_bos_token_id(), tok.encode_special("<|assistant_end|>")
    x, y = supervised_batch(encoded, bos, device)
    for i, (inputs, labels) in enumerate(encoded):
        assert y[i, len(inputs) - 1] == eos
        assert (y[i, len(inputs):] == -1).all()
        assert [value for value in labels if value != -1] == tok.encode(rows[i]["answer"]) + [eos]
    with pytest.raises(ValueError, match="context"):
        encode_rows(tok, rows, 8)

    cfg = GPTConfig(sequence_len=128, vocab_size=tok.get_vocab_size(), n_layer=1,
                    n_embd=64, n_head=2, n_kv_head=2, ffn_hidden_dim=128, compute_dtype="float32")
    model = build_model(cfg, device=device)
    loss = supervised_loss(model, x, y)
    total = 0
    numerator = 0
    for inputs, labels in encoded:
        count = sum(token != -1 for token in labels)
        a, b = supervised_batch([(inputs, labels)], bos, device)
        numerator += supervised_loss(model, a, b).detach() * count
        total += count
    torch.testing.assert_close(loss.detach(), numerator / total, atol=1e-6, rtol=1e-6)
    optim = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = model.lm_head.weight.detach().clone()
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    optim.step()
    assert not torch.equal(before, model.lm_head.weight)


def test_chinese_audit_independently_verifies_trace_and_eos():
    rows = [{"a": a, "b": b, "output": answer(a, b), "ended": True, "exact": True}
            for a, b in [(1, 1), (9, 9), (37, 58), (99, 99), (100, 100)]]
    assert score(rows, rows)["strict_exact_match"] == 1
    original = rows[1]
    for wrong in (original["output"].replace("9+9", "9-9"),
                  original["output"].replace("进1", "进0", 1), original["output"].replace("=18", "=17")):
        metrics = assess(original | {"output": wrong})
        assert metrics["answer_correct"] and not metrics["strict_exact_match"]
    assert not assess(original | {"ended": False})["strict_exact_match"]
    suffix = original["output"].split("\n")
    suffix.insert(-1, "额外内容")
    extra = assess(original | {"output": "\n".join(suffix)})
    assert extra["answer_correct"] and extra["trace_correct"] and not extra["strict_exact_match"]
    with pytest.raises(ValueError, match="exact flag"):
        score([original | {"ended": False}])
    with pytest.raises(ValueError, match="Duplicate"):
        score([original, original])
    with pytest.raises(ValueError, match="omit or add"):
        score(rows[:-1], rows)
    with pytest.raises(ValueError, match="Invalid"):
        score([original | {"a": -1}])


def test_audit_requires_authentic_terminal_token_and_no_tokens_after_eos():
    tok = RustBPETokenizer.train_from_iterator(["答案"], 512, mode="character")
    eos = tok.encode_special("<|assistant_end|>")
    ids = tok.encode("答案")
    row = {"output": "答案", "ended": True, "generated_ids": ids + [eos]}
    verify_generation_record(tok, eos, row, "output")
    with pytest.raises(ValueError, match="EOS disagrees"):
        verify_generation_record(tok, eos, row | {"generated_ids": ids}, "output")
    with pytest.raises(ValueError, match="after EOS"):
        verify_generation_record(tok, eos, row | {"generated_ids": ids + [eos, eos]}, "output")


def test_manifest_rejects_tampering_and_preserves_legacy_status(tmp_path):
    path = tmp_path / "legacy.pt"
    state = {"model": {"weight": torch.ones(1)}, "config": {}, "sha256": "token", "step": 1}
    save_state(path, state)
    assert resolve(path, "token")["status"] == "unverified"
    with pytest.raises(ValueError, match="Missing training manifest"):
        resolve(path, "token", require=True)
    train = tmp_path / "train.jsonl"
    train.write_text('{"terms":["1","2"]}\n')
    model_path = tmp_path / "new.pt"
    publish(model_path, state, experiment="test", parent=path, train=train,
            training_config={}, model_seed=1, data_seed=2, supervised_tokens=1, optimizer={})
    assert resolve(model_path, "token")["status"] == "unverified"
    with pytest.raises(ValueError, match="Tokenizer"):
        resolve(model_path, "different")
    train.write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve(model_path, "token")
    model_path.with_suffix(".manifest.json").unlink()
    with pytest.raises(ValueError, match="Missing training manifest"):
        load_experiment(model_path, load_state(model_path), "token")


def test_frozen_two_digit_and_depth_splits():
    from experiments.arithmetic import addition2_4060 as two_digit
    from experiments.arithmetic import addition_depth_experiment as depth
    from experiments.arithmetic.common.pairs import pair

    folds = two_digit.split(worked=True)
    assert folds == two_digit.split(worked=True)
    splits = [{pair(row["a"], row["b"]) for row in split} for split in folds.values()]
    assert sum(map(len, splits)) == len(set.union(*splits)) == 4095
    row = {"a": 99, "b": 99}
    wrong = two_digit.assess(row, {"output": "9+9=18;9+9+0=18;198", "ended": True}, True)
    assert wrong["answer_correct"] and not wrong["trace_correct"] and not wrong["strict_exact"]

    folds = depth.examples(cap=2)
    assert folds == depth.examples(cap=2)
    splits = [{pair(a, b) for _, a, b, _ in rows} for rows in folds.values()]
    assert sum(map(len, splits)) == len(set.union(*splits))
    assert max(n for rows in folds.values() for n, *_ in rows) == 9
    longer = depth.extrapolation(1729, 2)
    assert {n for n, *_ in longer} == {10, 12, 16}
    assert all(len(str(a)) == len(str(b)) == n for n, a, b, _ in longer)
    assert all(pair(a, b) not in set.union(*splits) for _, a, b, _ in longer)
    fixed, matched, compute = [
        depth.configurations([1, 2], 48, 64, 265, [control], 100, 100)
        for control in ("fixed-width", "equal-parameters", "equal-flops")
    ]
    assert fixed[0]["hidden_size"] == fixed[1]["hidden_size"] == 48
    parameter_gap = abs(matched[0]["planned_parameters"] - matched[1]["planned_parameters"])
    fixed_gap = abs(fixed[0]["planned_parameters"] - fixed[1]["planned_parameters"])
    assert parameter_gap < fixed_gap
    assert compute[1]["base_steps"] < compute[0]["base_steps"]


def test_small_groups_share_calibration_and_frozen_test():
    from experiments.arithmetic import addition_small_sample_experiment as small

    pool, val, calibration, test = small.select()
    assert small.select() == (pool, val, calibration, test)
    assert small.select(test_per_class=1)[:3] == (pool, val, calibration)
    assert (len(pool), len(val), len(calibration)) == (20, 16, 8)
    groups = [{small.pair_key(*pair) for pair in rows} for rows in (pool, val, calibration, test)]
    assert sum(map(len, groups)) == len(set.union(*groups))
    tokens = RustBPETokenizer.train_from_iterator(
        ("".join(small.format_example(*pair)) + "\n" for pair in calibration), 768, mode="character")
    assert small.packable(tokens, pool + val + calibration, "chinese") < small.CONTEXT
    _, output = small.format_example(37, 58)
    assert small.score_prediction(37, 58, output, True, sft=True, style="chinese")["exact"]
    assert small.score_prediction(37, 58, output + "\n", True, sft=False, style="chinese")["exact"]
    assert not small.score_prediction(37, 58, output, True, sft=False, style="chinese")["exact"]
    extra = small.score_prediction(37, 58, output + "多余内容", True, sft=True, style="chinese")
    assert extra["answer_correct"] and not extra["format_correct"] and not extra["exact"]
    missing = small.score_prediction(37, 58, output, False, sft=True, style="chinese")
    assert missing["reasoning_correct"] and not missing["exact"]


def test_holdout_freeze_history_and_sweep_original_admission(tmp_path):
    from experiments.arithmetic.common.pairs import history_pairs, pair
    from experiments.arithmetic.sum_holdout import frozen_final
    from experiments.arithmetic.sum_sweep import _training_pairs, expand
    from experiments.arithmetic.window_sum import reference

    previous = tmp_path / "history.jsonl"
    previous.write_text('{"terms":["01","02","04"]}\n', encoding="utf-8")
    history, count = history_pairs([previous])
    assert {pair(1, 2), pair(3, 4)} == history and count == 2
    directory = tmp_path / "final"
    final, first = frozen_final(directory, (2, 4), 2, set(history), "model1", "run1")
    again, second = frozen_final(directory, (2, 4), 2, set(history), "model2", "run2")
    assert final == again and first["sha256"] == second["sha256"] and second["previous_uses"] == 1
    assert history.isdisjoint(pair(a, b) for a, b in expand(final))
    with pytest.raises(ValueError, match="overlaps"):
        frozen_final(directory, (2, 4), 2, {pair(*final[0]["terms"])}, "model3", "run3")

    original = tmp_path / "train.jsonl"
    original.write_text('{"terms":[4,"003"],"target":"wrong"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="incorrect reference"):
        _training_pairs([], 1, original)
    with pytest.raises(ValueError, match="overlaps"):
        _training_pairs([], 1, original, historical=history)
    original.write_text(f'{{"terms":[4,3],"target":"{reference(4, 3)}"}}\n{{"terms":[3,"04"]}}\n', encoding="utf-8")
    assert _training_pairs([], 1, original) == [["4", "3"]]
    with pytest.raises(ValueError, match="duplicate"):
        _training_pairs([], 2, original)


def test_window_sum_exact_two_step_resume(tmp_path):
    from experiments.arithmetic import window_sum
    from experiments.arithmetic.arithmetic_run import assert_optimizer_equal

    tokenizer = RustBPETokenizer.train_from_iterator(
        [window_sum.question(12, 39), window_sum.reference(12, 39), "0123456789+"], 512, mode="character")
    tokenizer.save(tmp_path / "tokenizer")
    common = ["--tokenizer", str(tmp_path / "tokenizer"), "--device", "cpu", "--steps", "2", "--batch-size", "2",
              "--width", "64", "--train-size", "8", "--validation-per-count", "1"]
    full, cut, resumed = [tmp_path / name for name in ("full", "cut", "resumed")]
    window_sum.main([*common, "--fresh", "--output-root", str(full)])
    window_sum.main([*common, "--fresh", "--output-root", str(cut), "--stop-after", "1"])
    parent = next(cut.glob("*/model.pt"))
    window_sum.main([*common, "--load", str(parent), "--resume", "--output-root", str(resumed)])
    target, replay = [next(directory.glob("*/model.pt")) for directory in (full, resumed)]
    want, got = load_state(target), load_state(replay)
    for key in ("model", "optimizer", "scheduler", "sampler", "cpu_rng", "step"):
        assert_optimizer_equal(got[key], want[key], key)
    manifest = resolve(replay, require=True)["manifest"]
    assert manifest["parent_checkpoint_id"] == resolve(parent, require=True)["checkpoint_id"]
    assert manifest["supervised_tokens"] == resolve(target, require=True)["manifest"]["supervised_tokens"]
