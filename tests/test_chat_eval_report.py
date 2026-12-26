from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from nanochat.assistant_response import ToolEvent
from eval.chat_eval import _tool_summary, run_categorical_eval, run_generative_eval
from eval.gsm8k import run_gsm8k_eval


class _Tokenizer:
    def encode_special(self, symbol):
        return {"<|python_start|>": 256, "<|python_end|>": 257}[symbol]

    def render_for_completion(self, conversation, *, max_tokens=2048):
        assert max_tokens is None
        return [1, 2]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)

    def get_bos_token_id(self):
        return 0

    def encode(self, value):
        return [ord(value)]


class _Policy:
    def check_request(self, *args, **kwargs):
        pass

    def check_sequence_len(self, *args, **kwargs):
        pass


class _Model:
    def __init__(self, *, nonfinite=False):
        self.nonfinite = nonfinite

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, ids):
        logits = torch.zeros((*ids.shape, 68))
        logits[:, :, 65] = float("nan") if self.nonfinite else 4.0
        return logits


class _Task:
    def __init__(self, answer="A"):
        self.case = {"messages": [{"role": "user", "content": "只写 A"},
                                  {"role": "assistant", "content": answer}],
                     "letters": ["A", "B"]}

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.case

    def evaluate(self, conversation, completion):
        return completion == conversation["messages"][-1]["content"]


class _CountingTask(_Task):
    def __init__(self, count=3):
        super().__init__()
        self.reads = [0] * count

    def __len__(self):
        return len(self.reads)

    def __getitem__(self, index):
        self.reads[index] += 1
        return self.case


class _CountingTokenizer(_Tokenizer):
    def __init__(self):
        self.renders = 0

    def render_for_completion(self, conversation, *, max_tokens=2048):
        self.renders += 1
        return super().render_for_completion(conversation, max_tokens=max_tokens)


@pytest.mark.parametrize("actual", [0, 1, 3])
def test_evaluators_reject_incorrect_candidate_count(monkeypatch, actual):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["num_samples"] == 2
            result = ([prompt + [65]] * actual, [[0, 0, 1]] * actual)
            if kwargs.get("return_metadata"):
                return *result, [{"finish_reason": "length", "generated_token_ids": [65],
                                  "generated_sample_masks": [1]}] * actual
            return result

    with pytest.raises(ValueError, match="2 candidates"):
        run_generative_eval(_Task(), _Tokenizer(), _Model(), Engine(), 2, 1, 0.0, 50)
    with pytest.raises(ValueError, match="2 candidates"):
        list(run_gsm8k_eval(
            _Task(), _Tokenizer(), Engine(), ddp_rank=0, ddp_world_size=1,
            eval_policy=_Policy(), model=_Model(), device_batch_size=2,
            eval_settings=SimpleNamespace(enable_tools=False, seed=1),
            max_completion_tokens=1, num_samples=2,
        ))


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_core_replaces_report_without_modifying_linked_checkpoint(tmp_path, monkeypatch, link):
    import sys
    from eval import base_eval

    checkpoint = tmp_path / "base_checkpoints" / "d2" / "model_000002.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "base_eval" / "base_model_000002.csv"
    output.parent.mkdir()
    if link == "symlink":
        output.symlink_to(checkpoint)
    else:
        output.hardlink_to(checkpoint)
    monkeypatch.setattr(sys, "argv", ["base_eval", "--eval=core", "--device-type=cpu"])
    monkeypatch.setattr(base_eval, "get_base_dir", lambda: str(tmp_path))
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: None)
    monkeypatch.setattr(base_eval, "compute_init", lambda dev: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(base_eval, "compute_cleanup", lambda: None)
    monkeypatch.setattr(base_eval, "load_model", lambda *a, **kw: (
        None, None, {"step": 2, "model_config": {"sequence_len": 8}},
    ))
    scores = {"results": {}, "core_metric": 0.5}
    monkeypatch.setattr(base_eval, "evaluate_core", lambda *a, **kw: scores)
    for metric in (0.5, 0.75):
        scores["core_metric"] = metric
        base_eval.main()
        assert checkpoint.read_bytes() == b"checkpoint"
        assert not output.is_symlink()
        assert output.read_text().strip().endswith(f"{metric:.6f}")
    scores["results"] = {"bad_row": 0.5}
    with pytest.raises(KeyError, match="centered_results"):
        base_eval.main()
    assert output.read_text().strip().endswith("0.750000")
    assert list(output.parent.iterdir()) == [output]


def test_base_eval_explicit_stage_directories_keep_same_step_reports_separate(tmp_path, monkeypatch):
    import sys
    from dataclasses import asdict

    from eval import base_eval
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: None)
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=64, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    for stage, score in (("mid", 0.25), ("cpt", 0.75)):
        checkpoint = tmp_path / "pipeline" / stage
        save_checkpoint(checkpoint, 1, model.state_dict(), None, {"model_config": asdict(config)},
                        tokenizer=tokenizer)
        monkeypatch.setattr(base_eval, "evaluate_core", lambda *args, **kwargs: {
            "results": {}, "core_metric": score,
        })
        monkeypatch.setattr(sys, "argv", [
            "base_eval", "--eval=core", "--device-type=cpu", "--attention-backend=sdpa",
            "--checkpoint-dir", str(checkpoint), "--step=1",
        ])
        base_eval.main()

    reports = list((tmp_path / "base_eval").glob("*.csv"))
    assert len(reports) == 2
    assert sorted(report.read_text().strip().split()[-1] for report in reports) == ["0.250000", "0.750000"]


def test_base_eval_named_models_keep_same_step_reports_separate(tmp_path, monkeypatch):
    import sys
    from eval import base_eval
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from test_checkpoint_manager import make_tokenizer, small_config

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: None)
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    for family, tag, score in [("base", "d2", .25), ("base", "d4", .5), ("cpt", "d4", .75)]:
        model = GPT(config)
        model.init_weights()
        directory = tmp_path / CHECKPOINT_FAMILIES[family] / tag
        save_checkpoint(directory, 2, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
        monkeypatch.setattr(base_eval, "evaluate_core", lambda *a, **kw: {"results": {}, "core_metric": score})
        monkeypatch.setattr(sys, "argv", [
            "base_eval", "--eval=core", "--device-type=cpu", "--attention-backend=sdpa",
            "--source", family, "--model-tag", tag, "--step=2",
        ])
        base_eval.main()
    base_eval.main()  # Re-evaluation of the same checkpoint keeps a stable name.
    reports = list((tmp_path / "base_eval").glob("*.csv"))
    assert sorted(report.read_text().split()[-1] for report in reports) == ["0.250000", "0.500000", "0.750000"]


@pytest.mark.parametrize("length", [1, 32, 128, 129])
def test_base_eval_sample_only_feeds_remaining_context(tmp_path, monkeypatch, capsys, length):
    import sys
    from eval import base_eval
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from test_checkpoint_manager import make_tokenizer, small_config

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    config.sequence_len = length
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    monkeypatch.setattr(sys, "argv", [
        "base_eval", "--eval=sample", "--device-type=cpu", "--attention-backend=sdpa",
        "--checkpoint-dir", str(tmp_path), "--step=0",
    ])
    calls = []
    generate = base_eval.Engine.generate_batch

    def inspect(self, tokens, **options):
        calls.append((len(tokens), options["max_tokens"]))
        return generate(self, tokens, **options)

    monkeypatch.setattr(base_eval.Engine, "generate_batch", inspect)
    base_eval.main()
    output = capsys.readouterr().out
    assert output.count("Skipping preview") + len(calls) == 8
    if length == 1:
        assert not calls
    else:
        assert calls[-1] == (1, min(128, length - 1))
        assert all(budget == min(16, length - n) for n, budget in calls[:-1])


def test_generative_item_report_keeps_real_stop_and_tool_mode(monkeypatch):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["enable_tools"] is False
            assert kwargs["return_metadata"] is True
            assert kwargs["seed"] == 99
            return [prompt + [65]], [[0, 0, 1]], [{
                "finish_reason": "length", "generated_count": 1,
                "generated_token_ids": [65], "generated_sample_masks": [1],
                "terminal_token_id": None,
            }]

    accuracy, items = run_generative_eval(
        _Task(), _Tokenizer(), _Model(), Engine(), 1, 1, 0.0, 50,
        report_items=True, enable_tools=False, seed=99,
    )
    assert accuracy == 1.0
    assert len(items) == 1
    assert items[0]["completions"] == ["A"]
    assert items[0]["generation"][0]["finish_reason"] == "length"
    assert items[0]["responses"][0]["content"] == "A"
    assert len(items[0]["input_sha256"]) == 64


def test_generative_tool_report_scores_only_assistant_text(monkeypatch):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    names = ("<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>")
    control = dict(zip(names, range(256, 260), strict=True))
    expression = (49, 43, 49)
    generated = [256, *expression, 257, 258, 50, 259, 65]
    masks = [1, 1, 1, 1, 1, 0, 0, 0, 1]

    class Tokenizer(_Tokenizer):
        def encode_special(self, symbol):
            return control[symbol]

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            return [prompt + generated], [[0, 0, *masks]], [{
                "finish_reason": "length", "generated_token_ids": generated, "generated_sample_masks": masks,
                "tool_events": [asdict(ToolEvent(0, 7, "success", True, expression, (50,)))],
            }]

    tokenizer = Tokenizer()
    raw_completion = tokenizer.decode(generated)
    accuracy, items = run_generative_eval(
        _Task("A"), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50, report_items=True,
    )
    assert accuracy == 1.0
    assert items[0]["completions"] == ["A"]
    assert items[0]["raw_completions"] == [raw_completion]
    assert run_generative_eval(_Task("A"), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50) == 1.0
    assert items[0]["responses"][0]["content"] == "A"
    assert items[0]["responses"][0]["tool_calls"][0]["expression"] == "1+1"
    assert items[0]["responses"][0]["tool_results"][0]["status"] == "success"
    assert _tool_summary(items) == {"calls": 1, "successes": 1, "failures": 0}
    assert run_generative_eval(_Task(raw_completion), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50) == 0.0


def test_categorical_item_report_and_nonfinite_gate(monkeypatch):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    task, tokenizer, policy = _Task(), _Tokenizer(), _Policy()
    accuracy, items = run_categorical_eval(task, tokenizer, _Model(), 1,
                                           context_policy=policy, report_items=True)
    assert accuracy == 1.0
    assert items[0]["completion"] == "A"
    assert items[0]["answer"] == "A"
    with pytest.raises(ValueError, match="nonfinite scored logits"):
        run_categorical_eval(task, tokenizer, _Model(nonfinite=True), 1,
                             context_policy=policy, report_items=True)


@pytest.mark.parametrize(("cache_bytes", "expected_reads"), [
    (64 * 1024 * 1024, 1), (0, 2),
])
def test_generative_preflight_reuses_bounded_local_examples(monkeypatch, cache_bytes, expected_reads):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    monkeypatch.setattr("eval.chat_eval._PREFLIGHT_CACHE_BYTES", cache_bytes)
    task, tokenizer = _CountingTask(), _CountingTokenizer()

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            return [prompt + [65]], [[0, 0, 1]], [{
                "finish_reason": "length", "generated_token_ids": [65], "generated_sample_masks": [1],
            }]

    accuracy = run_generative_eval(task, tokenizer, _Model(), Engine(), 1, 1, 0.0, 50)
    assert accuracy == 1.0
    assert task.reads == [expected_reads] * len(task)
    assert tokenizer.renders == expected_reads * len(task)


def test_categorical_preflight_reuses_batched_examples(monkeypatch):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    task, tokenizer = _CountingTask(), _CountingTokenizer()
    accuracy, items = run_categorical_eval(task, tokenizer, _Model(), 2,
                                           context_policy=_Policy(), report_items=True)
    assert accuracy == 1.0
    assert len(items) == len(task)
    assert task.reads == [1] * len(task)
    assert tokenizer.renders == len(task)


@pytest.mark.parametrize("evaluation", ["generative", "categorical"])
def test_full_prompt_is_rejected_before_scoring(monkeypatch, evaluation):
    monkeypatch.setattr("eval.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class TruncatingTokenizer(_Tokenizer):
        def render_for_completion(self, conversation, *, max_tokens=4):
            full = [1] * conversation["prompt_length"]
            return full if max_tokens is None else full[:max_tokens]

    class Task(_Task):
        def __getitem__(self, index):
            return {**self.case, "prompt_length": 6}

    class LimitedPolicy(_Policy):
        def check_request(self, prompt_length, budget, **kwargs):
            if prompt_length + budget > 5:
                raise ValueError("above context limit")

        def check_sequence_len(self, prompt_length, **kwargs):
            if prompt_length > 4:
                raise ValueError("above context limit")

    class NoScoringModel(_Model):
        def __call__(self, ids):
            raise AssertionError("model scoring started before context preflight")

    class NoGenerationEngine:
        context_policy = LimitedPolicy()

        def generate_batch(self, prompt, **kwargs):
            raise AssertionError("generation started before context preflight")

    task, tokenizer, model = Task(), TruncatingTokenizer(), NoScoringModel()
    with pytest.raises(ValueError, match=r"Context preflight rejected 1/1 selected examples.*No examples were skipped or scored"):
        if evaluation == "generative":
            run_generative_eval(task, tokenizer, model, NoGenerationEngine(), 1, 1, 0.0, 50)
        else:
            run_categorical_eval(task, tokenizer, model, 1, context_policy=LimitedPolicy())
