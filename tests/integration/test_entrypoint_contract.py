"""Check module and documented CLI references without requiring a GPU."""

import ast
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("nanochat", "scripts", "tasks", "chat", "data")


class EntrypointContractTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash on Linux/WSL")
    def test_gpu_launchers_stop_before_data_setup_when_fa2_is_unavailable(self):
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "NANOCHAT_BASE_ATTENTION_BACKEND": "",
            "NANOCHAT_BASE_DIR": "",
            "NANOCHAT_NPROC_PER_NODE": "1",
            "NANOCHAT_PYTHON": sys.executable,
            "NANOCHAT_TRAIN_ATTENTION_BACKEND": "fa2",
        }
        for profile in ("a800", "4090"):
            with self.subTest(profile=profile):
                result = subprocess.run(
                    ["bash", f"launchers/{profile}.sh"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("FA2 is unavailable: requested 1 CUDA device(s), found 0", result.stderr)
                self.assertNotIn("NANOCHAT_BASE_DIR", result.stderr)

    def test_cuda_training_requires_explicit_attention_before_loading_inputs(self):
        for module, flags in (
            ("base.base_train", ["--data-dir", "unused"]),
            ("mid.mid_train", ["--data-dir", "unused", "--allow-unaudited-data"]),
            ("sft.chat_sft", []),
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", f"scripts.{module}", "--device-type=cuda", *flags],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("CUDA training requires --attention-backend", result.stderr)

    def test_cuda_training_rejects_unavailable_fa2_before_loading_inputs(self):
        result = subprocess.run(
            [
                sys.executable, "-c",
                'import runpy, sys; sys.modules["flash_attn"] = None; '
                'runpy.run_module("scripts.base.base_train", run_name="__main__")',
                "--device-type=cuda", "--attention-backend=fa2", "--data-dir", "unused",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--attention-backend=fa2: cannot force FA2", result.stderr)

    def test_reward_training_rejects_fp16_before_loading_data(self):
        for module, data_flag in (
            ("scripts.preference.chat_rm", "--preference-train"),
            ("scripts.prm.chat_prm", "--process-train"),
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, data_flag, "unused.jsonl",
                     "--device-type=cpu", "--hardware-preset=off"],
                    cwd=ROOT,
                    env={**os.environ, "NANOCHAT_DTYPE": "float16"},
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("training requires GradScaler", result.stderr)

    def test_rl_rejects_reward_guards_without_matching_reward_source(self):
        for flags, message in (
            (("--fail-on-reward-overoptimization",), "requires --reward-source=reward_model or hybrid"),
            (("--reward-source=reward_model", "--process-reward-mode=dense"),
             "dense process rewards require --reward-source=verifier or hybrid"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    [sys.executable, "-m", "scripts.rl.chat_rl", "--device-type=cpu",
                     "--hardware-preset=off", *flags],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)

    def test_sft_rejects_invalid_cli_ranges_before_loading_checkpoint(self):
        for flag in (
            "--load-optimizer=2", "--chatcore-max-cat=0", "--grad-clip-norm=-1",
        ):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [sys.executable, "-m", "scripts.sft.chat_sft", "--device-type=cpu",
                     "--hardware-preset=off", flag],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(flag.split("=")[0], result.stderr.splitlines()[-1])

    def test_sft_requires_explicit_training_data(self):
        result = subprocess.run(
            [sys.executable, "-m", "scripts.sft.chat_sft", "--device-type=cpu",
             "--hardware-preset=off", "--local-sft-val", "unused.jsonl"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("specify SFT training data", result.stderr)

    def test_sft_requires_explicit_local_validation(self):
        result = subprocess.run(
            [sys.executable, "-m", "scripts.sft.chat_sft", "--device-type=cpu",
             "--hardware-preset=off", "--local-sft-train", "unused.jsonl"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("requires both --local-sft-train and --local-sft-val", result.stderr)

    def test_training_entrypoints_accept_help(self):
        for name in ("tokenizer.tok_train", "base.base_train", "sft.chat_sft", "rl.chat_rl"):
            with self.subTest(module=name):
                result = subprocess.run(
                    [sys.executable, "-m", f"scripts.{name}", "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_internal_import_modules_exist(self):
        missing = []
        for package in PACKAGES:
            for path in (ROOT / package).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module] if node.module else []
                    elif isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    else:
                        continue
                    for name in names:
                        if name.split(".")[0] not in PACKAGES:
                            continue
                        target = ROOT.joinpath(*name.split("."))
                        if not target.is_dir() and not target.with_suffix(".py").is_file():
                            missing.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
        self.assertEqual(missing, [])

    def test_data_entrypoints_accept_help(self):
        for name in (
            "acquisition.download_hf_dataset_full",
            "tasks.prepare_task_data",
            "base.clean_pretrain_jsonl",
            "base.prepare_pretrain_data",
            "sft.prepare_sft_parquet",
            "rl.prepare_rl_parquet",
        ):
            with self.subTest(module=name):
                result = subprocess.run(
                    [sys.executable, "-m", f"data.{name}", "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_documented_python_module_commands_exist(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        modules = set(
            re.findall(r"\b(?:python|python3)\s+-m\s+((?:scripts|tasks|chat|data)(?:\.\w+)+)", readme)
        )
        self.assertTrue(modules)
        for name in sorted(modules):
            with self.subTest(module=name):
                self.assertTrue(ROOT.joinpath(*name.split(".")).with_suffix(".py").is_file())
