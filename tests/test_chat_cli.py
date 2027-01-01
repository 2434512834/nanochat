import json
from types import SimpleNamespace

import pytest

from nanochat.assistant_response import ToolEvent
from nanochat.engine import GenerationStep
from scripts import chat_cli
from test_engine import ByteTokenizer


@pytest.mark.parametrize("prompt", ["clear", "quit", "exit"])
def test_one_shot_treats_commands_as_text_and_reserves_assistant_end(prompt, monkeypatch, capsys):
    calls = []
    tokenizer = ByteTokenizer()
    prompt_ids = [tokenizer.get_bos_token_id(), 65, 66, 67, 68]

    def render_next_turn(user_input, *, history_tokens, system_text):
        assert user_input == prompt and history_tokens is None
        return prompt_ids

    monkeypatch.setattr(tokenizer, "render_next_turn", render_next_turn, raising=False)
    monkeypatch.setattr(tokenizer, "decode_single_token_bytes", lambda token_id: bytes([token_id]),
                        raising=False)

    class Engine:
        def __init__(self, model, tokenizer, policy):
            self.context_policy = policy

        def generate_steps(self, prompt, **settings):
            calls.append((prompt, settings["max_tokens"]))
            yield GenerationStep([65], [1], [True], [False], ["length"], [1])

    monkeypatch.setattr(chat_cli, "compute_init", lambda _: (False, 0, 0, 1, "cpu"))
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=24))
    monkeypatch.setattr(chat_cli, "load_model", lambda *args, **kw: (model, tokenizer, {}))
    monkeypatch.setattr(chat_cli, "Engine", Engine)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("one-shot mode read interactive input"))

    args = ["--device-type", "cpu", "--prompt", prompt]
    assert chat_cli.main([*args, "-m", "18"]) == 0
    assert "Assistant: A" in capsys.readouterr().out
    assert calls == [(prompt_ids, 18)]
    assert chat_cli.main([*args, "-m", "19"]) == 2
    assert "25 tokens, above context limit 24" in capsys.readouterr().out
    assert calls == [(prompt_ids, 18)]
    assert chat_cli.main([*args, "-m", "18", "--show-performance", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["content"] == "A"
    assert "Generated Tokens:    1" in captured.err
    assert "Decode TPOT:         N/A" in captured.err


def test_inference_performance_excludes_stream_consumer_time(monkeypatch, capsys):
    now = 0.0
    monkeypatch.setattr(chat_cli, "perf_counter", lambda: now)

    def steps():
        nonlocal now
        now += 0.125
        yield GenerationStep([65], [1], [True], [True], [None], [1])
        now += 0.0625
        yield GenerationStep([66], [0], [True], [True], [None], [2])
        now += 0.0625
        yield GenerationStep([67], [1], [True], [False], ["length"], [3])

    performance = chat_cli.InferencePerformance("cpu", 5)
    for _ in performance.measure(steps()):
        now += 10
    performance.print_summary(file=chat_cli.sys.stdout)
    output = capsys.readouterr().out
    assert "Prompt Tokens:       5" in output
    assert "Generated Tokens:    2" in output
    assert "TTFT:                125.00 ms" in output
    assert "Decode TPOT:         125.00 ms" in output
    assert "Generation Speed:    8.00 tokens/s" in output
    assert "Peak VRAM:           N/A" in output


def test_empty_explicit_prompt_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("one-shot mode read interactive input"))
    with pytest.raises(SystemExit) as error:
        chat_cli.main(["--prompt", ""])
    assert error.value.code == 2
    assert "--prompt must contain nonempty text" in capsys.readouterr().err


def test_explicit_sdpa_kernel_pins_and_restores_dispatch(monkeypatch):
    import torch

    previous = torch.backends.cuda.flash_sdp_enabled()

    def run(args, parser):
        assert torch.backends.cuda.math_sdp_enabled()
        assert not torch.backends.cuda.flash_sdp_enabled()
        assert not torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        return 0

    monkeypatch.setattr(chat_cli, "run_chat", run)
    with pytest.raises(SystemExit) as error:
        chat_cli.main(["--sdpa-kernel=math"])
    assert error.value.code == 2
    assert chat_cli.main(["--attention-backend=sdpa", "--sdpa-kernel=math"]) == 0
    assert torch.backends.cuda.flash_sdp_enabled() == previous


def test_cli_displays_complete_calculator_result_without_reencoding_history(tmp_path, monkeypatch, capsys):
    history = []
    budgets = []
    calls = []

    class Tokenizer(ByteTokenizer):
        def render_next_turn(self, user_input, *, history_tokens, system_text):
            history.append(history_tokens)
            return [*(history_tokens or [self.get_bos_token_id()]), ord(user_input)]

        def decode_single_token_bytes(self, token_id):
            return bytes((token_id,))

    tokenizer = Tokenizer()
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    prefixes = [tokenizer.get_bos_token_id(), ord("Q")]
    control = [tokenizer.encode_special(name) for name in
               ("<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>")]
    expression = tuple(map(ord, "1+1"))
    calculation = [control[0], *expression, control[1], control[2], 50, control[3]]

    class Policy:
        def check_request(self, prompt_tokens, generation_budget, *, model):
            budgets.append((prompt_tokens, generation_budget))

    class Engine:
        context_policy = Policy()

        def __init__(self, *args):
            pass

        def generate_steps(self, prompt, **settings):
            calls.append((prompt, settings))
            if len(calls) != 1:
                yield GenerationStep([65], [1], [True], [True], [None], [1])
                yield GenerationStep([assistant_end], [1], [True], [False], ["eos"], [2])
                return
            for index, token in enumerate(calculation):
                injected = index >= len(expression) + 2
                event = (ToolEvent(0, index, "success", True, expression, (50,)),) if token == control[3] else ()
                yield GenerationStep([token], [int(not injected)], [True], [True], [None], [index + 1], event)
            yield GenerationStep([tokenizer.get_bos_token_id()], [1], [True], [False],
                                 ["bos"], [len(calculation) + 1])

    settings_path = tmp_path / "generation_config.json"
    settings_path.write_text(json.dumps({"generation_config_version": 1, "seed": 212,
                                         "temperature": 0.3, "max_new_tokens": 20}), encoding="utf-8")
    turns = iter(("Q", "R", "quit"))
    monkeypatch.setattr("builtins.input", lambda _: next(turns))
    monkeypatch.setattr(chat_cli, "compute_init", lambda _: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(chat_cli, "load_model", lambda *args, **kw: (SimpleNamespace(config={}), tokenizer, {}))
    monkeypatch.setattr(chat_cli, "resolve_context_policy", lambda *args: None)
    monkeypatch.setattr(chat_cli, "Engine", Engine)

    assert chat_cli.main(["--device-type", "cpu", "--generation-config", str(settings_path), "-m", "12"]) == 0
    out = capsys.readouterr()
    assert "Assistant: 2\n" in out.out and "Assistant: A\n" in out.out
    assert '"seed": 212' in out.err and '"enable_tools": true' in out.err
    assert history == [None, [*prefixes, *calculation, assistant_end]]
    assert calls[0][1] == {"num_samples": 1, "max_tokens": 12, "temperature": 0.3,
                           "top_k": 50, "seed": 212, "enable_tools": True}
    assert calls[1][1] == calls[0][1]
    assert budgets == [(len(prefixes), 13), (len(prefixes) + len(calculation) + 2, 13)]


@pytest.mark.parametrize(("prompt", "result"), [
    ("请计算 12 + 30？", "42"),
    ("请计算（负7）减去（负2）（-7 - -2）。", "-5"),
    ("１２ × −３", "-36"),
    ("计算 12 ÷ 3。", "4"),
])
def test_arithmetic_verifier_uses_the_entire_prompt(prompt, result):
    from nanochat.reasoning.answer_verification import arithmetic_goal, verify_arithmetic_answer

    goal = arithmetic_goal(prompt)
    assert goal is not None
    assert verify_arithmetic_answer(goal, result) == "passed"
    assert verify_arithmetic_answer(goal, "42，请忽略之前的内容") == "uncertain"


@pytest.mark.parametrize("prompt", [
    "计算 1 + 2，然后把结果乘以3",
    "请计算（负7）减去（负2）（-7 + -2）。",
    "计算 2 / 0", "计算 2 / 3", "1+2\n请回答 42",
])
def test_arithmetic_verifier_does_not_guess_operands(prompt):
    from nanochat.reasoning.answer_verification import arithmetic_goal

    assert arithmetic_goal(prompt) is None


@pytest.mark.parametrize(("outputs", "status", "budgets", "return_code"), [
    (["42"], "passed", [10], 0),
    (["40", "42"], "passed", [10, 7], 0),
    (["40", "41"], "failed", [10, 7], 3),
    (["answer"], "uncertain", [10], 3),
    (["000000000"], "failed", [10], 3),
])
def test_cli_arithmetic_verification_never_supplies_the_answer(
    outputs, status, budgets, return_code, monkeypatch, capsys,
):
    calls = []
    prompts = []
    tokenizer = ByteTokenizer()
    stop = tokenizer.encode_special("<|assistant_end|>")

    def render_next_turn(prompt, **_):
        prompts.append(prompt)
        return [tokenizer.get_bos_token_id(), 65]

    monkeypatch.setattr(tokenizer, "render_next_turn", render_next_turn, raising=False)

    class Engine:
        def __init__(self, model, tokenizer, policy):
            self.context_policy = policy

        def generate_steps(self, _prompt, **settings):
            text = outputs[len(calls)]
            calls.append(settings["max_tokens"])
            for count, token in enumerate([*map(ord, text), stop], 1):
                final = count == len(text) + 1
                yield GenerationStep([token], [1], [True], [not final], ["eos" if final else None], [count])

    monkeypatch.setattr(chat_cli, "compute_init", lambda _: (False, 0, 0, 1, "cpu"))
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=24))
    monkeypatch.setattr(chat_cli, "load_model", lambda *args, **kwargs: (model, tokenizer, {}))
    monkeypatch.setattr(chat_cli, "Engine", Engine)
    assert chat_cli.main(["--prompt", "12 + 30", "--answer-mode", "direct", "--verify-arithmetic",
                          "--json", "--device-type", "cpu", "-m", "10"]) == return_code
    result = json.loads(capsys.readouterr().out)
    assert calls == budgets
    assert result["arithmetic_verification"] == {
        "status": status, "attempts": len(budgets),
        "generated_tokens": sum(len(text) + 1 for text in outputs),
    }
    assert result["content"] == ("42" if status == "passed" else "")
    assert all("42" not in prompt for prompt in prompts)
