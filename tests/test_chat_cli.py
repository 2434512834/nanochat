import json
from types import SimpleNamespace

from nanochat.assistant_response import ToolEvent
from nanochat.engine import GenerationStep
from scripts import chat_cli
from test_engine import ByteTokenizer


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
