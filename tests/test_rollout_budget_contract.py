"""Exercise the real episode loop on the CPU without Torch or a model.

Only inference decorators, verifier interfaces and the interactive environment
are replaced. This file can run in isolation with the Python standard library.
"""
import importlib.util
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class FakeSession:
    def __init__(self, env):
        self.done = self.passed = False
        self.workspace = None
        self.state = 0

    def step(self, text):
        self.state += 1
        self.done = self.passed = text == "answer"
        return "readout"


def load_rollout():
    path = Path(__file__).resolve().parents[1] / "nanochat/rollout/__init__.py"
    spec = importlib.util.spec_from_file_location("budget_test_rollout", path)
    module = importlib.util.module_from_spec(spec)
    stubs = {
        "torch": SimpleNamespace(no_grad=lambda: lambda fn: fn),
        "nanochat.rewards": SimpleNamespace(
            score=lambda _v, _history, text, gold, _env: float(text == gold),
            suspicious=lambda _text, _repeat: False, validate=None),
        "nanochat.agent.session": SimpleNamespace(
            Session=FakeSession, transition=None, validate_interactive=None),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class Tokenizer:
    def decode(self, tokens):
        return {(3,): "lookup", (4,): "answer"}[tuple(tokens)]

    def get_special_tokens(self):
        return ["<|assistant_end|>"]

    def encode_special(self, token):
        return 9

    def render_next_turn(self, text, *, history_tokens):
        return history_tokens + [7, 8]


class Model:
    def generate(self, prefix, max_tokens, **kwargs):
        return iter(([3, 9] if len(prefix) == 2 else [4, 9])[:max_tokens])


class RolloutBudgetTests(unittest.TestCase):
    def episode(self, budget, *, interactive=False, limit=32, evaluate=True):
        args = SimpleNamespace(episode_budget=budget, group_size=2, reply_budget=2)
        task = (("agent", [], [], {"interactive": True}, 0) if interactive else
                ("exact", [{"action": "lookup", "observation": "readout"}], [], {}, 0))
        example = (([1, 2, 4], [-100, 4, 9]),)
        return load_rollout().sample_group(
            Model(), Tokenizer(), example, random.Random(9), limit, args,
            None, evaluate, {(1, 2): task}, audit=True)

    def test_nonterminal_action_at_budget_has_no_dangling_observation(self):
        for interactive in (False, True):
            for evaluate in (False, True):
                with self.subTest(interactive=interactive, evaluate=evaluate):
                    samples = self.episode(2, interactive=interactive, evaluate=evaluate)
                    self.assertEqual(len(samples), 1 if evaluate else 2)
                    for (ids, labels), reward, lengths, issue, _ in samples:
                        self.assertEqual(len(ids), len(labels))
                        self.assertEqual((ids, labels), ([1, 2, 3], [-100, 3, 9]))
                        self.assertEqual((reward, lengths, issue), (0., (2,), "budget"))

    def test_no_budget_left_takes_precedence_over_future_context(self):
        (_, labels), reward, lengths, issue, _ = self.episode(2, limit=4)[0]
        self.assertEqual((reward, lengths, issue), (0., (2,), "budget"))
        self.assertEqual(labels, [-100, 3, 9])

    def test_terminal_action_exactly_at_budget_is_successful(self):
        for interactive in (False, True):
            with self.subTest(interactive=interactive):
                (ids, labels), reward, lengths, issue, _ = self.episode(
                    4, interactive=interactive)[0]
                self.assertEqual((reward, lengths, issue), (1., (2, 2), ""))
                self.assertEqual(len(ids), len(labels))
                self.assertEqual(labels, [-100, 3, 9, -100, -100, 4, 9])

    def test_context_still_applies_with_remaining_budget(self):
        (ids, labels), reward, _, issue, _ = self.episode(4, limit=5, interactive=True)[0]
        self.assertEqual((reward, issue), (0., "context"))
        self.assertEqual(len(ids), len(labels))


if __name__ == "__main__":
    unittest.main()
