from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.evaluation import dialogue_eval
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
        {"step": 4, "resolved_checkpoint": reference},
    ))
    monkeypatch.setattr(dialogue_eval, "Engine", FixedEngine)
    assert dialogue_eval.main([
        "--input", str(source), "--output", str(output), "--model-tag", "tiny", "--max-new-tokens", "1",
    ]) == 0
    report, attestation = load_report_with_attestation(output)
    assert attestation["resolved_checkpoint"] == reference
    assert report["suite_config"]["conversations"] == 1
    assert report["suite_config"]["input_fingerprint"].startswith("sha256:")


def test_dialogue_report_rejects_output_inside_input_directory(tmp_path, capsys):
    existing = tmp_path / "data"
    existing.mkdir()
    output = existing / "new.json"
    with pytest.raises(SystemExit, match="2"):
        dialogue_eval.main(["--input", str(existing), "--output", str(output), "--model-tag", "tiny"])
    assert "output must be outside the input directory" in capsys.readouterr().err
    assert not output.exists()
