"""Offline checks of sample_group() reward shaping with a controlled scorer."""
import argparse
import importlib.util
from types import ModuleType
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load_sampler():
    path = Path(__file__).resolve().parents[1] / "nanochat/rollout/__init__.py"
    spec = importlib.util.spec_from_file_location("controlled_bonus_rollout", path)
    mod = importlib.util.module_from_spec(spec)
    # Stand in for a six-step process verifier. No GPU or Torch dependency.
    stubs = {
        "torch": SimpleNamespace(no_grad=lambda: lambda fn: fn),
        "nanochat.rewards": SimpleNamespace(
            score=lambda _v, _hist, text, _gold, _env: int(text) / 6,
            suspicious=lambda _text, _repeat: False, validate=None),
        "nanochat.agent.session": SimpleNamespace(
            Session=None, transition=None, validate_interactive=None),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod.sample_group


class BonusTests(unittest.TestCase):
    def sample(self, solved, head, *, strict=True, audit=False, include_raw=False):
        tok = SimpleNamespace(encode_special=lambda _s: 9,
                              get_special_tokens=lambda: ["<|assistant_end|>"],
                              decode=lambda ids: str(ids[0]))
        model = SimpleNamespace(generate=lambda *_a, **_kw: iter([solved, 9]))
        args = SimpleNamespace(group_size=2, reply_budget=2, verifier="process")
        if strict is not None:
            args.verified_bonus_only = strict
        ex = (([1, 2, 6], [-100, 6, 9]),)
        return load_sampler()(model, tok, ex, Random(9), 16, args, lambda *_: head,
                              False, None, audit=audit, include_raw=include_raw)[0]

    def test_parser_and_resume_identity(self):
        root = Path(__file__).resolve().parents[1] / "nanochat/training_routes"
        name = "_bonus_test_package"
        package = ModuleType(name)
        package.__path__ = [str(root)]
        torch = ModuleType("torch")
        torch.distributed = ModuleType("torch.distributed")
        torch.nn = ModuleType("torch.nn")
        torch.nn.functional = ModuleType("torch.nn.functional")
        stubs = {
            name: package, "torch": torch, "torch.nn": torch.nn,
            "torch.nn.functional": torch.nn.functional, "torch.distributed": torch.distributed,
            "nanochat.rewards": SimpleNamespace(NAMES=("process",)),
            name + ".episodes": SimpleNamespace(prompt=None, sample_group=None, stream_groups=None),
            name + ".advantages": SimpleNamespace(group_advantages=None, verifiable_group_signal=None),
        }
        with patch.dict(sys.modules, stubs):
            policy = importlib.import_module(name + ".policy")
            options = importlib.import_module(name + ".stage_options")
            parser = argparse.ArgumentParser(allow_abbrev=False)
            policy.add_options(parser)
            for argv, enabled in (([], False), (["--verified-bonus-only"], True)):
                args = parser.parse_args(argv)
                args.sampler, args.adaptive_tasks = "uniform", False
                policy.check_options(parser, args)
                self.assertIs(args.verified_bonus_only, enabled)
                settings = options.stage_settings(args)
                if enabled:
                    self.assertIs(settings["verified_bonus_only"], True)
                else:
                    self.assertNotIn("verified_bonus_only", settings)

    def test_strict_mode_preserves_partial_order(self):
        self.assertLess(self.sample(3, .96)[1], self.sample(4, .04)[1])
        self.assertEqual(self.sample(3, .96)[1], .5)

    def test_legacy_configuration_unchanged(self):
        for setting in (None, False):
            self.assertAlmostEqual(self.sample(3, .96, strict=setting)[1], .74)

    def test_verified_success_keeps_auxiliary_bonus(self):
        self.assertAlmostEqual(self.sample(6, .96)[1], 1.24)

    def test_raw_verifier_reward_is_preserved_separately(self):
        _, shaped, raw = self.sample(3, .96, strict=False, include_raw=True)
        self.assertAlmostEqual(shaped, .74)
        self.assertAlmostEqual(raw, .5)

    def test_joint_audit_receives_original_components(self):
        _, raw, _, _, bonus = self.sample(3, .96, audit=True)
        self.assertEqual(raw, .5)
        self.assertAlmostEqual(bonus, .24)


if __name__ == "__main__":
    unittest.main()
