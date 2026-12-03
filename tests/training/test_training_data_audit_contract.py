import json

import pytest

from nanochat.fingerprints import strict_json_loads
from nanochat.data_quality.multidomain import held_out_overlap, normalize_record
from tasks.sft.sft_audit import audit_split, leakage_between


@pytest.mark.parametrize("payload", [r'{"outer":["\ud800"]}', r'{"\udfff":1}'])
def test_strict_json_rejects_nested_unpaired_surrogates(payload):
    with pytest.raises(ValueError, match="input.jsonl:1:.*isolated Unicode surrogate"):
        strict_json_loads(payload, source="input.jsonl:1")
    assert strict_json_loads(r'"\ud83d\ude00"') == "😀"


def test_rl_heldout_normalizes_unicode_without_folding_code_case():
    train = [{"id": "train", "prompt": "Print café"}]
    assert held_out_overlap(train, [{"id": "val", "prompt": "Print cafe\u0301"}])["prompt_overlap"]
    assert not held_out_overlap(train, [{"id": "val", "prompt": "print café"}])["prompt_overlap"]
    with pytest.raises(ValueError, match="fixture: prompt"):
        normalize_record({"domain": "math", "prompt": "bad\x00text"}, source="fixture")


def test_sft_audit_checks_partial_history_and_case_sensitive_answers(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    prompt = {"role": "user", "content": "Name the variable"}
    answer = {"role": "assistant", "content": "VALUE", "reasoning_content": "analysis"}
    train.write_text(
        "\n".join(json.dumps({"messages": [prompt, item]}) for item in (
            answer, {**answer, "content": "value"},
        )),
        encoding="utf-8",
    )
    val.write_text(json.dumps({"messages": [
        prompt, answer, {"role": "user", "content": "Why?"},
        {"role": "assistant", "content": "Because."},
    ]}), encoding="utf-8")
    train_report = audit_split("train", [train], max_chars=25)
    val_report = audit_split("val", [val])
    assert train_report["conflicting_answer_prompts"] == 1
    assert train_report["reasoning_content_chars"] == 16
    assert len(train_report["overlong"]) == 2
    leakage = leakage_between(train_report, val_report)
    assert leakage["supervised_context_leaks"]
    assert not leakage["prompt_leaks"]
