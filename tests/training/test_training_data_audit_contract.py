import json
import random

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


@pytest.mark.parametrize("bad", ["a\x00b", "a\u202eb", "a\ufffdb"])
def test_preference_formats_share_character_validation(bad):
    from tasks.preference import normalize_preference_record

    clean = {"prompt": "question", "chosen": "good", "rejected": "bad"}
    user = {"role": "user", "content": "question"}
    assistant = {"role": "assistant", "content": bad}
    for record in (
        {**clean, "prompt": bad},
        {**clean, "chosen": bad},
        {**clean, "chosen": [assistant]},
        {**clean, "rejected": ["first", bad]},
        {**clean, "messages": [{**user, "content": bad}]},
        {"chosen": [user, assistant], "rejected": [user, {**assistant, "content": "bad"}]},
    ):
        with pytest.raises(ValueError):
            normalize_preference_record(record)


def test_preference_audit_counts_each_reversed_pair_once():
    from tasks.preference import normalize_preference_record, preference_reversal_stats

    rows = [
        normalize_preference_record({"prompt": prompt, "chosen": chosen, "rejected": rejected})
        for prompt, chosen, rejected in [
            ("same", "A", "B"), ("same", "B", "A"), ("same", "A", "B"), ("other", "B", "A"),
        ]
    ]
    assert preference_reversal_stats(rows) == {"unique_pairs": 3, "reversed_pairs": 1}


def test_disk_rows_and_compact_sampling_preserve_order(tmp_path):
    from nanochat.data_loaders.disk_rows import DiskRows
    from nanochat.data_quality.data_sharding import padded_distributed_indices
    from tasks.common import TaskMixture
    from tasks.preference import LocalPreferenceDataset

    path = tmp_path / "preferences.jsonl"
    path.write_text("".join(
        json.dumps({"prompt": str(index), "chosen": "yes", "rejected": "no"}) + "\n"
        for index in range(5)
    ), encoding="utf-8")
    dataset = LocalPreferenceDataset(path)
    assert isinstance(dataset.rows, DiskRows)
    expected = [(task, index) for task, length in enumerate((5, 3)) for index in range(length)]
    random.Random(42).shuffle(expected)
    mix = TaskMixture([dataset, LocalPreferenceDataset(path, stop=3)])
    assert [row["messages"][0]["content"] for row in mix] == [str(index) for _, index in expected]
    shard, pad = padded_distributed_indices(len(dataset), 2, 1)
    assert list(shard) == [1, 3, 0]
    assert pad == 1


def test_hub_disk_snapshot_preserves_rows_after_source_changes(tmp_path, monkeypatch):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tasks import common

    monkeypatch.setattr(common, "get_base_dir", lambda: tmp_path)
    root = common.hub_task_data_directory("test/example")
    root.mkdir(parents=True)
    first = root / "first.parquet"
    second = root / "second.parquet"
    pq.write_table(pa.table({"text": list(range(300))}), first, row_group_size=256)
    pq.write_table(pa.table({"text": list(range(300, 600))}), second, row_group_size=256)
    (root / "manifest.json").write_text(json.dumps([second.name, first.name]), encoding="utf-8")
    dataset = common.load_hub_dataset("test/example")
    expected = [*range(300, 600), *range(300)]
    shuffled = dataset.shuffle(seed=42)
    first.unlink()
    assert len(dataset) == dataset.content_contract["rows"] == 600
    assert [dataset[index]["text"] for index in (0, 255, 256, 299, 300, 599)] == [
        expected[index] for index in (0, 255, 256, 299, 300, 599)
    ]
    assert [shuffled[index]["text"] for index in range(5)] == [
        expected[index] for index in np.random.default_rng(42).permutation(600)[:5]
    ]
