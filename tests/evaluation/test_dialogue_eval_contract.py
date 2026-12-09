from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.evaluation import dialogue_eval
from scripts.evaluation.generation_metrics import GenerationMetrics
from nanochat.runtime.checkpoint_identity import RESOLVED_CHECKPOINT_PATH_KEY
from tasks.eval_artifacts import load_report_with_attestation


class FixedTokenizer:
    def render_for_completion(self, conversation, *, assistant_prefill_mode):
        return [1, 2, 3, 4]

    def get_stop_token_ids(self):
        return (0,)

    def decode(self, tokens):
        return "answer" if tokens == [5] else ""


class FixedEngine:
    def __init__(self, model=None, tokenizer=None):
        pass

    def generate_batch(self, prompt, *, max_tokens, **kwargs):
        assert max_tokens == 1
        return [prompt + [5]], None


def test_dialogue_eval_uses_final_logit_at_context_limit():
    messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    turns = list(dialogue_eval.generate_dialogue(
        FixedEngine(), FixedTokenizer(), messages, context_limit=4,
        max_new_tokens=1, history="reference", require_full_budget=True,
    ))
    assert turns[0]["status"] == "generated"
    assert turns[0]["exact_match"]


def test_dialogue_report_binds_checkpoint_and_consumed_inputs(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "report.json"
    source.write_text('{"prompt":"question","completion":"answer"}\n', encoding="utf-8")
    reference = {"source": "sft", "model_tag": "tiny", "step": 4, "checkpoint_sha256": "sha256:" + "a" * 64}
    monkeypatch.setattr(dialogue_eval, "load_model", lambda *args, **kwargs: (
        SimpleNamespace(config=SimpleNamespace(sequence_len=4)), FixedTokenizer(),
        {"step": 4, "resolved_checkpoint": reference,
         "model_config": {"sequence_len": 4}, "tokenizer_fingerprint": "sha256:" + "b" * 64,
         RESOLVED_CHECKPOINT_PATH_KEY: str(tmp_path / "model_000004.pt")},
    ))
    monkeypatch.setattr(dialogue_eval, "Engine", FixedEngine)
    assert dialogue_eval.main([
        "--input", str(source), "--output", str(output), "--model-tag", "tiny", "--max-new-tokens", "1",
    ]) == 0
    report, attestation = load_report_with_attestation(output)
    assert attestation["resolved_checkpoint"] == reference
    assert report["suite_config"]["conversations"] == 1
    assert report["suite_config"]["input_fingerprint"].startswith("sha256:")
    assert report["schema"] == "nanochat.dialogue_generation_review.v2"
    assert report["checkpoint_path"] == str(tmp_path / "model_000004.pt")
    assert report["tokenizer_fingerprint"] == "sha256:" + "b" * 64
    assert report["model_config_fingerprint"].startswith("sha256:")
    assert report["eval_code_version"].startswith("sha256:")
    assert "git_commit" in report


def test_dialogue_report_rejects_output_inside_input_directory(tmp_path, capsys):
    existing = tmp_path / "data"
    existing.mkdir()
    output = existing / "new.json"
    with pytest.raises(SystemExit, match="2"):
        dialogue_eval.main(["--input", str(existing), "--output", str(output), "--model-tag", "tiny"])
    assert "output must be outside the input directory" in capsys.readouterr().err
    assert not output.exists()


def test_generation_repetition_and_normal_stops_use_generated_rows():
    metrics = GenerationMetrics()
    metrics.add({"status": "generated", "generation": "哈哈哈哈", "finish_reason": "eos",
                 "generated_tokens": 4})
    metrics.add({"status": "generated", "generation": "春夏秋", "finish_reason": "max_new_tokens",
                 "generated_tokens": 3})
    metrics.add({"status": "context_overflow"})
    report = metrics.report()
    assert report["planned_responses"] == 3
    assert report["generated_responses"] == 2
    assert report["normal_stop_rate"] == report["length_truncation_rate"] == 0.5
    assert report["average_response_tokens"] == 3.5
    assert report["char_repetition_rate"] == 3 / 7
    assert report["ngram_repetition_rate"] == 2 / 5
