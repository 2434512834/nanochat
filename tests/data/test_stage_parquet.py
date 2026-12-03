import json

import pytest

from data.rl.prepare_rl_parquet import main as convert_rl
from data.sft.prepare_sft_parquet import main as convert_sft
from tasks.local_sft import LocalSFT
from tasks.multidomain import MultiDomainTask


def test_sft_parquet_preserves_training_messages_and_options(tmp_path):
    source = tmp_path / "train.jsonl"
    output = tmp_path / "train.parquet"
    row = {
        "messages": [
            {"role": "user", "content": "还剩几个？"},
            {"role": "assistant", "content": "3", "reasoning_content": "5 - 2"},
        ],
        "sft_options": {"truncation": "error"},
    }
    plain_row = {"messages": row["messages"][:1] + [{"role": "assistant", "content": "3"}]}
    source.write_text("\n".join(json.dumps(record) for record in (row, plain_row)), encoding="utf-8")

    convert_sft(["--input", str(source), "--output", str(output)])
    assert LocalSFT(output).rows == LocalSFT(source).rows
    convert_sft(["--input", str(tmp_path), "--output", str(output), "--overwrite"])
    assert LocalSFT(output).rows == LocalSFT(source).rows
    with pytest.raises(ValueError, match="expected rl.v1 Parquet"):
        MultiDomainTask(output)

    before = output.read_bytes()
    source.write_text(json.dumps(row) + '\n{"messages": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        convert_sft(["--input", str(source), "--output", str(output), "--overwrite"])
    assert output.read_bytes() == before


def test_rl_parquet_preserves_verifier_and_task_data(tmp_path):
    source = tmp_path / "train.jsonl"
    output = tmp_path / "train.parquet"
    source.write_text(
        json.dumps({
            "id": "math-1",
            "domain": "math",
            "prompt": "What is 5 minus 2?",
            "verifier": {"type": "math_answer", "expected": "3"},
            "metadata": {"curriculum": {"level": 1}},
        }),
        encoding="utf-8",
    )
    convert_rl(["--input", str(source), "--output", str(output)])
    task = MultiDomainTask(output)
    assert task.rows == MultiDomainTask(source).rows
    assert task.evaluate(task[0], "3")
    assert not task.evaluate(task[0], "4")
