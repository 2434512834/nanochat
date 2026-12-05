import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("module", "flags", "message"),
    [
        (
            "scripts.base.base_train",
            ["--data-dir", "{path}", "--allow-unaudited-data", "--resume-from-step", "1"],
            "BASE state/cursor resume is unavailable for fp16",
        ),
        (
            "scripts.sft.chat_sft",
            ["--model-source", "sft", "--load-optimizer", "1", "--resume"],
            "exact SFT resume is unavailable for fp16",
        ),
        (
            "scripts.preference.chat_dpo",
            ["--preference-train", "{path}"],
            "float16 DPO training is unsupported",
        ),
        (
            "scripts.preference.chat_rm",
            ["--preference-train", "{path}"],
            "float16 RM training requires GradScaler",
        ),
        (
            "scripts.rl.chat_rl",
            ["--task-train", "{path}", "--task-val", "{path}"],
            "float16 RL training is unsupported",
        ),
    ],
)
def test_unsupported_fp16_stage_paths_fail_before_model_load(tmp_path, module, flags, message):
    fixture = tmp_path / "fixture.jsonl"
    fixture.write_text("{}\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "--device-type",
            "cpu",
            "--hardware-preset",
            "off",
            *(flag.replace("{path}", str(fixture)) for flag in flags),
        ],
        cwd=ROOT,
        env={**os.environ, "NANOCHAT_DTYPE": "float16", "NANOCHAT_BASE_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert message in result.stderr, result.stderr


@pytest.mark.parametrize(("flag", "value", "message"), [
    ("--temperature", "0.8", "on-policy RL requires --temperature=1.0"),
    ("--top-k", "2", "on-policy RL requires --top-k=0"),
])
def test_rl_rejects_non_on_policy_sampling(tmp_path, flag, value, message):
    fixture = tmp_path / "fixture.jsonl"
    fixture.write_text("{}\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable, "-m", "scripts.rl.chat_rl",
            "--device-type", "cpu", "--hardware-preset", "off",
            "--task-train", str(fixture), "--task-val", str(fixture), flag, value,
        ],
        cwd=ROOT,
        env={**os.environ, "NANOCHAT_DTYPE": "float32", "NANOCHAT_BASE_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert message in result.stderr, result.stderr
