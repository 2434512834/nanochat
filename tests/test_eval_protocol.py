import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from nanochat.engine import GenerationStep
from nanochat.assistant_response import ToolEvent
from nanochat.eval_protocol import context_band, tool_outcomes
from scripts import eval_zh_modes
from nanochat.fixed_eval import sha256_file, load_suite, summarize_results
from scripts import fixed_eval as cli


def test_paired_mode_changes():
    first = dict(id="a", turn_index=0, episode_id="x", domain="name", answer="A",
                 correct=True, prompt_token_sha256="first")
    later = dict(first, id="b", turn_index=1, correct=False)
    before = [first, later]
    after = [dict(later, correct=True), dict(first, correct=False)]
    row = eval_zh_modes.paired_changes(before, after)["name"]
    assert row["correct_to_wrong"] == ["a"] and row["wrong_to_correct"] == ["b"]
    assert eval_zh_modes.paired_changes(before, after, followups_only=True)["name"]["total"] == 1
    with pytest.raises(ValueError, match="Initial prompt"):
        eval_zh_modes.paired_changes(before, [dict(first, prompt_token_sha256="other"), later])


def test_context_bands():
    policy = SimpleNamespace(train_context_len=8, validated_context_len=16)
    assert [context_band(policy, n) for n in (8, 9, 16, 17)] == [
        "training", "validated_extension", "validated_extension", "unvalidated"]


def test_tool_results_are_not_answer_scores():
    success = {"status": "success"}
    results = tool_outcomes([([], True), ([success], False), ([success, {"status": "error"}], True)])
    assert results["all_succeeded"]["accuracy"] == 0
    assert results["any_failed"] == {"correct": 1, "total": 1, "accuracy": 1}
    assert results["no_call"]["correct"] == 1
    assert tool_outcomes([])["no_call"]["accuracy"] is None


def test_multiturn_history_modes(tmp_path, monkeypatch):
    suite = Path(__file__).resolve().parents[1] / "eval/zh_multiturn_dev_v1.jsonl"
    digest = sha256_file(suite)
    cases, _ = load_suite(suite, expected_sha256=digest)
    answers = {c["id"]: c["answer"] for c in cases}
    answers["name_correction-4"] = "小雨"
    episodes = summarize_results(cases, answers)["episodes"]
    assert episodes["accuracy"] == 4 / 5
    assert episodes["items"]["name_correction"]["first_failed_turn"] == 4
    assert episodes["by_turn"]["4"]["accuracy"] == 0
    assert episodes["after_incorrect_turn"]["accuracy"] == 1
    assert episodes["followups_by_domain"]["name_correction"]["accuracy"] == 4 / 5

    class Tokenizer:
        def get_bos_token_id(self):
            return 1

        def encode_special(self, symbol):
            return {"<|assistant_end|>": 2, "<|python_start|>": 4, "<|python_end|>": 5,
                    "<|output_start|>": 6, "<|output_end|>": 7}[symbol]

        def render_for_completion(self, conversation, *, max_tokens):
            return [1, *(ord(c) for m in conversation["messages"] for c in m["content"]), 3]

        def decode(self, tokens):
            return "错" if tokens else ""

    prompts = []
    checked = []

    class Engine:
        def __init__(self, *args):
            pass

        def generate_steps(self, prompt, **kwargs):
            assert len(prompt) == checked[-1]
            prompts.append(prompt)
            trace = [4, 49, 5, 6, 49, 7] if kwargs["enable_tools"] else []
            for i, token in enumerate([*trace, 777, 2]):
                event = (ToolEvent(0, i, "success", True, (49,), (49,)),) if token == 7 else ()
                forced = 3 <= i < len(trace)
                yield GenerationStep([token], [int(not forced)], [True], [token != 2],
                                     ["eos" if token == 2 else None], [i + 1], event)

    policy = SimpleNamespace(train_context_len=1024, validated_context_len=None, runtime_max_len=1024,
                             check_request=lambda n, budget, model: checked.append(n))
    model = SimpleNamespace(config=None, attention_backend="sdpa", cos=torch.zeros(1))
    monkeypatch.setattr(cli, "preflight_offline", lambda **kw: [])
    monkeypatch.setattr(cli, "compute_init", lambda _: (False, 0, 0, 1, torch.device("cpu")))
    monkeypatch.setattr(cli, "compute_cleanup", lambda: None)
    monkeypatch.setattr(cli, "load_model", lambda *a, **kw: (model, Tokenizer(), {"checkpoint_id": "test"}))
    monkeypatch.setattr(cli, "tokenizer_sha256", lambda _: "0" * 64)
    monkeypatch.setattr(cli, "source_fingerprint", lambda _: {"sha256": "1" * 64})
    monkeypatch.setattr(cli, "resolve_context_policy", lambda *a: policy)
    monkeypatch.setattr(cli, "Engine", Engine)
    hashes = set()
    for mode in ("self", "gold"):
        prompts.clear()
        output = tmp_path / f"{mode}.json"
        assert cli.main(["--source", "sft", "--device-type", "cpu", "--suite", str(suite),
                         "--suite-sha256", digest, "--output", str(output), "--history", mode,
                         "--tools", "off"]) == 0
        report = json.loads(output.read_text(encoding="utf-8"))
        hashes.add(report["protocol"]["protocol_sha256"])
        assert len(prompts) == len(cases) == 19
        for case, prompt in zip(cases, prompts, strict=True):
            assert prompt.count(777) == (case["turn_index"] if mode == "self" else 0)
            assert prompt.count(2) == prompt.count(777)
            assert ord("错") not in prompt
        # The first user prompt already quotes the requested acknowledgement.
        assert prompts[1].count(ord("记")) == (2 if mode == "gold" else 1)
        assert report["by_context_band"]["training"]["total"] == 19
    assert len(hashes) == 2
    monkeypatch.setattr(cli, "build_model", cli.load_model)
    monkeypatch.setenv("WORLD_SIZE", "1")
    out = tmp_path / "modes"
    prompts.clear()
    assert eval_zh_modes.main(["--checkpoint-dir", str(tmp_path), "--step", "1",
                               "--output-dir", str(out)]) == 0
    protocols = set()
    for path in out.glob("*-*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        protocol = report["protocol"]
        settings = protocol["settings"]["generation"]
        assert path.stem == f"{settings['history']}-{settings['tools']}"
        assert len(report["items"]) == 84
        for item in report["items"]:
            expected = item["rendered_prompt_tokens"] + 128 + int(item["episode_id"] is not None)
            assert item["reserved_request_tokens"] == expected
        assert report["episodes"]["total"] == 18
        state = "no_call" if settings["tools"] == "off" else "all_succeeded"
        assert report["sample_answers_by_tool"][state]["total"] == 84
        assert report["sample_answers_by_tool"][state]["correct"] == 0
        protocols.add(protocol["protocol_sha256"])
    assert len(protocols) == 4
    # Inspect the second prompt of each run in runner order.
    assert [6 in prompts[i * 84 + 1] for i in range(4)] == [False, False, False, True]
    assert [4, 49, 5, 6, 49, 7, 777, 2] == prompts[253][len(prompts[252]):len(prompts[252]) + 8]


def test_four_modes_with_real_tiny_checkpoint(tmp_path, monkeypatch):
    from dataclasses import asdict
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(cli, "autodetect_device_type", lambda: "cpu")
    tokenizer = RustBPETokenizer.train_from_iterator(["你好，结果是2。\n" * 30], 275)
    config = GPTConfig(sequence_len=512, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=32, window_pattern="L")
    model = GPT(config)
    model.init_weights()
    directory = tmp_path / "checkpoint"
    save_checkpoint(directory, 1, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tokenizer)
    out = tmp_path / "runs"
    assert eval_zh_modes.main(["--checkpoint-dir", str(directory), "--step", "1",
                               "--output-dir", str(out), "--max-new-tokens", "2"]) == 0
    comparisons = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert len(comparisons["contrasts"]) == 4
    for contrast in comparisons["contrasts"].values():
        expected = 60 if contrast["followups_only"] else 84
        assert sum(row["total"] for row in contrast["by_domain"].values()) == expected
    for path in out.glob("*-*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["generation"]["coverage"]["completed"] == 84
        assert all(0 < row["generation"]["generated_tokens"] <= 2 for row in report["items"])
