import json
import sqlite3

import pytest
import torch

from eval.arithmetic_acceptance import Completion, GreedyEvaluator, chain_inference, score, score_chain
from eval.arithmetic_acceptance_report import _small_training_from_receipts, load_evaluation, report
from eval.fixed_scoring import sha256_file
from nanochat.context_policy import resolve_context_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer


def test_arithmetic_scores_carry_final_and_native_eos_separately():
    row = {"operands": [19, 23], "expected": 42, "arm": "B", "columns": [[12, 2, 1], [4, 4, 0]]}
    good = "逐位：12,2,1;4,4,0\n答案：42"
    result = score(row, Completion(good, [], "eos"))
    assert result["complete_success"] and result["steps_correct"]
    assert result["carry_accuracy"] == 1.0
    unfinished = score(row, Completion(good, [], "length"))
    assert unfinished["answer_content_correct"] and not unfinished["exact_success"]
    wrong_step = score(row, Completion(good.replace("12,2,1", "12,2,0"), [], "eos"))
    assert wrong_step["exact_success"] and not wrong_step["complete_success"]
    assert wrong_step["carry_accuracy"] == 0.5
    ambiguous = score(row, Completion("答案：41\n答案：42", [], "eos"))
    assert not ambiguous["answer_content_correct"]
    numeric_only = score(row, Completion("最终答案：42。", [], "length"))
    assert numeric_only["answer_content_correct"] and not numeric_only["exact_success"]


def test_chain_feeds_back_the_model_partial_even_if_it_is_wrong():
    requests_by_round = []

    def generate(requests):
        requests_by_round.append(requests)
        text = ["答案：31", "答案：61"][len(requests_by_round) - 1]
        return [Completion(text, [], "eos") for _ in requests]

    result, trace = chain_inference([[10, 20, 30]], generate, "{lhs}+{rhs}", 5)[0]
    assert [requests[0][0] for requests in requests_by_round] == ["10+20", "31+30"]
    assert result == 61
    graded = score_chain({"operands": [10, 20, 30], "expected": 60}, result, trace)
    assert not graded["correct"]
    assert graded["steps"][1]["local_arithmetic_correct"]
    assert not graded["steps"][1]["trajectory_prefix_correct"]


def test_batched_cache_preserves_independent_full_prefix_outputs():
    tok = RustBPETokenizer.train_from_iterator(["请加 3+2，答案：5。" * 30, "Please add 1+2." * 30], 275)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(48)
        model = GPT(GPTConfig(sequence_len=64, vocab_size=tok.get_vocab_size(), n_layer=1,
                              n_head=1, n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32"))
        model.init_weights()
    model.eval()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    model.context_policy = resolve_context_policy(model.config)
    evaluator = GreedyEvaluator(model, tok, "text", batch_size=8)
    requests = [("3+2", 5), ("1+2", 5), ("请加 3+2", 7)]
    actual = evaluator(requests)
    assert actual == GreedyEvaluator(model, tok, "text", batch_size=1)(requests)
    for (prompt, budget), completion in zip(requests, actual):
        raw = []
        for token in model.generate(evaluator.prompt_tokens(prompt), budget, temperature=0):
            raw.append(token)
            if token in evaluator.special:
                break
        assert completion.tokens == raw


def test_report_verifies_output_digest_and_does_not_promote_partial_test(tmp_path):
    destination = tmp_path / "evaluation" / "sft-test"
    destination.mkdir(parents=True)
    row = {"id": "case", "kind": "one_digit", "prompt": "1+2", "operands": [1, 2],
           "expected": 3, "arm": "A", "split": "test"}
    row["generation"] = score(row, Completion("答案：3", [], "eos"))
    raw = destination / "predictions.jsonl"
    raw.write_text(json.dumps(row) + "\n", encoding="utf-8")
    settings = {"stage": "sft", "split": "test", "full_suite": False, "chain_status": "not_run",
                "protocol": {"checkpoint_id": "new-model", "suite_sha256": "suite"},
                "predictions_sha256": sha256_file(raw), "all": {"count": 1}}
    (destination / "summary.json").write_text(json.dumps(settings), encoding="utf-8")
    report(tmp_path)
    final = json.loads((tmp_path / "stage_comparison.json").read_bytes())
    assert final["final_primary_arithmetic_status"] == "NOT RUN"
    assert json.loads((tmp_path / "heldout_predictions.jsonl").read_bytes())["id"] == "case"
    raw.write_text('{}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Prediction SHA256 differs"):
        load_evaluation(destination)


def test_small_training_counts_committed_exposure_at_the_checkpoint(tmp_path):
    native = tmp_path / "native"
    stage = "small-n1-seed4214"
    branch = native / "small" / stage
    checkpoint = branch / "base_checkpoints" / "arithmetic-small"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta_000002.json").write_text('{"checkpoint_id":"trained-model"}', encoding="utf-8")
    exposure = branch / "exposure"
    exposure.mkdir()
    with sqlite3.connect(exposure / "exposures_rank0.sqlite3") as db:
        db.executescript("""
            CREATE TABLE committed_steps(step INTEGER, documents INTEGER);
            CREATE TABLE fragment_counts(step INTEGER, continuations INTEGER);
            CREATE TABLE exposures(step INTEGER, sample_id TEXT, input_tokens INTEGER, supervised_tokens INTEGER);
            INSERT INTO committed_steps VALUES (1,1),(2,1),(3,1);
            INSERT INTO fragment_counts VALUES (1,0),(2,0),(3,0);
            INSERT INTO exposures VALUES (1,'known',4,3),(2,'known',4,3),(3,'known',4,3);
        """)
    (native / "metrics").mkdir()
    (native / "metrics" / f"{stage}.jsonl").write_text(
        '{"event":"process_end","elapsed_sec":1.0}\n', encoding="utf-8",
    )
    (tmp_path / "native-input-dir.txt").write_text(str(native), encoding="utf-8")
    actual = _small_training_from_receipts(tmp_path)[stage]
    assert actual["unique_train_examples"] == 1
    assert actual["committed_document_starts"] == 2
    assert actual["repeated_document_starts"] == 1
    assert actual["supervised_tokens"] == 6
